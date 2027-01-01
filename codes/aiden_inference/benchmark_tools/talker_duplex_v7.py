"""v7: two-stream duplex adapter for the token-id cache (283 h corpus).

Differences from v6 (duplex_v1):
  * text comes from token ids looked up in the thinker's frozen embedding matrix
    (the 5k cache stores ids, not 2560-d vectors), plus a learned silence row;
  * a word-progress embedding is added to the text path (word_pos: 1..254 inside
    a word, 255 = word-final frame, 0 = no text) -- the disambiguation signal that
    the turn-level clock lacked;
  * forced-aligned word timings drive the frame clock (t0_align5k);
  * cosine LR decay, longer schedule.

train: python talker_duplex_v7_5090.py train --run-name duplex_v7 --steps 40000
eval:  python talker_duplex_v7_5090.py eval  --run-name duplex_v7 --tf --limit 20
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FD = Path('/workspace/fd_work')
CKPT = FD / 't0_checkpoints'
CMP = Path('/workspace/speech_comparison')
EMBED = FD / 'thinker_embed.pt'
LATENT = 512
TEXT = 2560
CODEBOOK = 2048
DIM = 512
FRAME = 1920
BOOKS = 8
SILENCE_ID = -1


def causal_mask(length: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device),
                      diagonal=1)


def load_mimi(books: int = BOOKS):
    sys.path.insert(0, str(CMP / 'src/personaplex'))
    from moshi.models.loaders import get_mimi
    mimi = get_mimi(CMP / 'models/personaplex/tokenizer-e351c8d8-checkpoint125.safetensors',
                    device='cuda')
    mimi.set_num_codebooks(books)
    return mimi.eval()


def plain(out):
    if isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, 'audio_values'):
        out = out.audio_values
    return out


def load_embed():
    table = torch.load(EMBED, map_location='cuda')
    if table.dtype != torch.float16:
        table = table.half()
    print('EMBED_TABLE', tuple(table.shape), table.dtype, flush=True)
    return table


# ------------------------------------------------------------------------ data

class Duplex:
    def __init__(self, split: str, limit: int = 0, root: str | None = None,
                 hidden_root: str | None = None):
        base = Path(root) if root else (FD / ('t0_duplex5k' if split == 'train'
                                              else 't0_duplex5k_eval'))
        self.paths = sorted(base.glob('*.npz'))
        self.hidden_root = Path(hidden_root) if hidden_root else None
        if self.hidden_root is not None:
            self.paths = [p for p in self.paths
                          if (self.hidden_root / p.name).exists()]
            if not self.paths:
                raise FileNotFoundError(f'no hidden sidecars under {self.hidden_root}')
        if limit:
            self.paths = self.paths[:limit]
        if not self.paths:
            raise FileNotFoundError(base)
        print('DUPLEX_WINDOWS', split, len(self.paths), base.name, flush=True)

    def __len__(self) -> int:
        return len(self.paths)

    def get(self, i: int) -> dict:
        z = np.load(self.paths[i])
        item = {'user_codes': torch.from_numpy(z['user_codes']).long().cuda(),
                'agent_codes': torch.from_numpy(z['agent_codes']).long().cuda(),
                'tok': torch.from_numpy(z['tok']).long().cuda(),
                'user_active': torch.from_numpy(z['user_active']).float().cuda(),
                'agent_active': torch.from_numpy(z['agent_active']).float().cuda(),
                'frames': int(z['frames'][0])}
        if 'hidden' in z.files:
            item['hidden'] = torch.from_numpy(z['hidden']).float().cuda()
        elif self.hidden_root is not None:
            side = self.hidden_root / self.paths[i].name
            if side.exists():
                hz = np.load(side)
                item['hidden'] = torch.from_numpy(hz['hidden']).float().cuda()
        if 'word_pos' in z.files:
            item['word_pos'] = torch.from_numpy(z['word_pos']).long().cuda()
        return item


def make_batch(data: Duplex, idx: list[int], mimi, text_dropout: float, rng,
               embed=None, word_dropout: float = 0.1):
    items = [data.get(i) for i in idx]
    q = mimi.quantizer
    agent_z, user_z, texts, toks, valid = [], [], [], [], []
    word_pos, uact, aact, acodes, ucodes = [], [], [], [], []
    with torch.no_grad():
        for it in items:
            frames = it['frames']
            az = q.decode(it['agent_codes'][None])[0].T.float()
            uz = q.decode(it['user_codes'][None])[0].T.float()
            agent_z.append(torch.cat([torch.zeros_like(az[:1]), az[:-1]], dim=0))
            user_z.append(uz)
            toks.append(it['tok'])
            word_pos.append(it.get('word_pos') if 'word_pos' in it
                            else torch.zeros_like(it['tok']))
            v = torch.zeros(az.shape[0], device='cuda')
            v[:frames] = 1.0
            valid.append(v)
            uact.append(it['user_active'])
            aact.append(it['agent_active'])
            acodes.append(it['agent_codes'])
            ucodes.append(it['user_codes'])
    tok = torch.stack(toks)
    if text_dropout > 0:
        drop = torch.rand(tok.shape, device='cuda') < text_dropout
        tok = torch.where(drop, torch.full_like(tok, SILENCE_ID), tok)
    if embed is not None:
        safe = tok.clamp(min=0)
        text = embed[safe].float()
    elif all('hidden' in it for it in items):
        text = torch.stack([it['hidden'] for it in items])
    else:
        raise RuntimeError('text_source=hidden but no hidden field/sidecar found')
    hidden = (torch.stack([it['hidden'] for it in items])
              if all('hidden' in it for it in items) else None)
    return {'agent_z': torch.stack(agent_z), 'user_z': torch.stack(user_z),
            'text': text, 'tok': tok, 'valid': torch.stack(valid), 'hidden': hidden,
            'word_pos': torch.stack(word_pos),
            'agent_codes': torch.stack(acodes), 'user_codes': torch.stack(ucodes),
            'user_active': torch.stack(uact), 'agent_active': torch.stack(aact)}


# ----------------------------------------------------------------------- model

class Temporal(nn.Module):
    def __init__(self, dim: int = DIM, layers: int = 4, heads: int = 8):
        super().__init__()
        self.agent = nn.Linear(LATENT, dim)
        self.user = nn.Linear(LATENT, dim)
        self.text = nn.Linear(TEXT, dim)
        self.silence = nn.Parameter(torch.randn(TEXT) * 0.02)
        self.word = nn.Embedding(256, dim)
        nn.init.zeros_(self.word.weight)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 3, batch_first=True,
                                           norm_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, layers)

    def forward(self, agent_z, user_z, text, tok, word_pos=None):
        sil = (tok == SILENCE_ID)[..., None].to(text.dtype)
        text_in = text * (1 - sil) + self.silence.expand_as(text) * sil
        x = self.agent(agent_z) + self.user(user_z) + self.text(text_in)
        if word_pos is not None:
            x = x + self.word(word_pos.clamp(0, 255))
        return self.encoder(x, mask=causal_mask(x.shape[1], x.device))


class Depth(nn.Module):
    def __init__(self, books: int = 2 * BOOKS, dim: int = DIM, layers: int = 4,
                 heads: int = 8):
        super().__init__()
        self.books = books
        self.step_in = nn.ModuleList([nn.Linear(dim, dim) for _ in range(books)])
        self.prev_emb = nn.ModuleList([nn.Embedding(CODEBOOK, dim) for _ in range(books)])
        self.text_in = nn.Linear(TEXT, dim)
        self.silence = nn.Parameter(torch.randn(TEXT) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 3, batch_first=True,
                                           norm_first=True, dropout=0.0)
        self.body = nn.TransformerEncoder(layer, layers)
        self.heads = nn.ModuleList([nn.Linear(dim, CODEBOOK) for _ in range(books)])

    def step(self, h, k, tokemb=None, prev=None, mask=None, tok=None):
        if k == 0:
            sil = (tok == SILENCE_ID)[..., None].to(tokemb.dtype)
            text_in = tokemb * (1 - sil) + self.silence.expand_as(tokemb) * sil
            token = self.text_in(text_in)
        else:
            token = self.prev_emb[k](prev)
        return self.heads[k](self.body(self.step_in[k](h) + token, mask=mask))

    def forward(self, h, tokemb, codes, tok, mask=None):
        mask = causal_mask(h.shape[1], h.device) if mask is None else mask
        outs = []
        for k in range(self.books):
            prev = codes[:, k - 1] if k > 0 else None
            outs.append(self.step(h, k, tokemb, prev, mask, tok))
        return torch.stack(outs)


class DuplexTalker(nn.Module):
    def __init__(self, dim: int = DIM, tlayers: int = 4, dlayers: int = 4,
                 heads: int = 8):
        super().__init__()
        self.temporal = Temporal(dim, tlayers, heads)
        self.depth = Depth(2 * BOOKS, dim, dlayers, heads)

    def forward(self, agent_z, user_z, text, tok, codes, word_pos=None):
        h = self.temporal(agent_z, user_z, text, tok, word_pos)
        return self.depth(h, text, codes, tok)

    @torch.no_grad()
    def generate(self, agent_z, user_z, text, tok, word_pos=None, user_codes=None):
        h = self.temporal(agent_z, user_z, text, tok, word_pos)
        b, length = h.shape[:2]
        out = torch.zeros(b, 16, length, dtype=torch.long, device=h.device)
        mask = causal_mask(length, h.device)
        prev = None
        for k in range(16):
            logits = self.depth.step(h, k, text, prev, mask, tok)
            if k >= 8 and user_codes is not None:
                token = user_codes[:, :, k - 8]
            else:
                token = logits.argmax(-1)
            out[:, k] = token
            prev = token
        return out


# ---------------------------------------------------------------------- train

def train(args) -> None:
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    mimi = load_mimi()
    embed = load_embed() if args.text_source == 'emb' else None
    data = Duplex('train', args.train_windows, args.cache_root, args.hidden_root)
    model = DuplexTalker(args.dim, args.tlayers, args.dlayers, args.heads).cuda()
    print('PARAMS_M', round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
          'TEXT', args.text_source, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps,
                                                       eta_min=args.lr * 0.05)
    out = CKPT / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    weights = torch.ones(16, device='cuda')
    weights[0] = args.c0_weight
    weights[8:] = args.user_weight
    started = time.time()
    for step in range(1, args.steps + 1):
        idx = [rng.randrange(len(data)) for _ in range(args.batch)]
        b = make_batch(data, idx, mimi, args.text_dropout, rng, embed,
                       args.word_dropout)
        logits = model(b['agent_z'], b['user_z'], b['text'], b['tok'],
                       torch.cat([b['agent_codes'], b['user_codes']], dim=1),
                       b['word_pos'])
        loss = 0.0
        hits = torch.zeros(16, device='cuda')
        v = b['valid']
        denom = float(v.sum())          # per-codebook denominator (was summed 16x)
        for k in range(16):
            target = b['agent_codes'][:, k] if k < 8 else b['user_codes'][:, k - 8]
            ce = F.cross_entropy(logits[k].reshape(-1, CODEBOOK), target.reshape(-1),
                                 reduction='none').reshape(v.shape)
            loss = loss + weights[k] * (ce * v).sum() / (v.sum() + 1e-8)
            with torch.no_grad():
                hits[k] += ((logits[k].argmax(-1) == target).float() * v).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step <= 5 or step % 200 == 0:
            acc = (hits / max(denom, 1)).cpu()
            print(json.dumps({'step': step, 'loss': round(float(loss.detach()), 3),
                              'a0': round(float(acc[0]), 4),
                              'agent': round(float(acc[:8].mean()), 4),
                              'user': round(float(acc[8:].mean()), 4),
                              'lr': round(sched.get_last_lr()[0], 6),
                              'min': round((time.time() - started) / 60, 1)}), flush=True)
        if step % args.save_every == 0:
            torch.save({'model': model.state_dict(), 'args': vars(args)}, out / 'talker.pt')
            print('SAVED', step, flush=True)
    torch.save({'model': model.state_dict(), 'args': vars(args)}, out / 'talker.pt')
    (out / 'train_args.json').write_text(json.dumps(vars(args), indent=1))
    print('TRAIN_DONE', out, flush=True)


# ----------------------------------------------------------------------- eval

def eval_run(args) -> None:
    import soundfile as sf
    state = torch.load(CKPT / args.run_name / 'talker.pt', map_location='cuda',
                       weights_only=False)
    cfg = state['args']
    model = DuplexTalker(cfg['dim'], cfg['tlayers'], cfg['dlayers'], cfg['heads']).cuda()
    model.load_state_dict(state['model'])
    model.eval()
    mimi = load_mimi()
    embed = load_embed() if cfg.get('text_source') == 'emb' else None
    data = Duplex('eval', args.limit, args.eval_root, args.hidden_root_eval or args.hidden_root)
    tag = 'tf' if args.tf else 'duplex'
    out = FD / 't0/diag' / f'render_{args.run_name}_{tag}'
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = out / 'ref'
    ref_dir.mkdir(exist_ok=True)
    index = []
    hit_a = np.zeros(8)
    hit_u = np.zeros(8)
    frames = 0
    started = time.time()
    with torch.inference_mode():
        for n in range(len(data)):
            it = data.get(n)
            f = it['frames']
            tok = it['tok'][None]
            wp = it['word_pos'][None] if 'word_pos' in it else None
            text = (embed[tok.clamp(min=0)].float() if embed is not None
                    else it['hidden'][None])
            user_z = mimi.quantizer.decode(it['user_codes'][None])[0].T[None]
            truth_a = it['agent_codes'].cpu().numpy()
            truth_u = it['user_codes'].cpu().numpy()
            uc = it['user_codes'].T[None]
            if args.tf:
                az = mimi.quantizer.decode(it['agent_codes'][None])[0].T
                az = torch.cat([torch.zeros_like(az[:1]), az[:-1]], dim=0)[None]
                codes = model.generate(az, user_z, text, tok, wp, user_codes=None)
            else:
                rolled = np.zeros((16, f), np.int64)
                hist = torch.zeros(1, f, LATENT, device='cuda')
                for t in range(f):
                    az = torch.zeros(1, t + 1, LATENT, device='cuda')
                    if t > 0:
                        az[0, 1:] = hist[0, :t]
                    gen = model.generate(az, user_z[:, :t + 1], text[:, :t + 1],
                                         tok[:, :t + 1],
                                         wp[:, :t + 1] if wp is not None else None,
                                         user_codes=uc[:, :t + 1])
                    frame = gen[0, :, -1]
                    rolled[:, t] = frame.cpu().numpy()
                    hist[0, t] = mimi.quantizer.decode(frame[None, :, None].long())[0, :, 0]
                codes = torch.from_numpy(rolled)[None]
            a = codes[0, :8].cpu().numpy()
            u = codes[0, 8:].cpu().numpy()
            hit_a += (a[:, :f] == truth_a[:, :f]).sum(1)
            hit_u += (u[:, :f] == truth_u[:, :f]).sum(1)
            frames += f
            audio = plain(mimi.decode(torch.from_numpy(a[:, :f]).long().cuda()[None]))
            sf.write(out / f'w{n:04d}.wav',
                     np.clip(audio.detach()[0, 0].float().cpu().numpy(), -1, 1),
                     24000, subtype='PCM_16')
            ref = plain(mimi.decode(torch.from_numpy(truth_a[:, :f]).long().cuda()[None]))
            sf.write(ref_dir / f'w{n:04d}.wav',
                     np.clip(ref.detach()[0, 0].float().cpu().numpy(), -1, 1),
                     24000, subtype='PCM_16')
            index.append({'id': f'w{n:04d}', 'frames': int(f),
                          'wav': str(ref_dir / f'w{n:04d}.wav'), 'text': ''})
            if n % 5 == 0:
                print('render', n, f, round(time.time() - started, 1), 's', flush=True)
    (out / 'index.json').write_text(json.dumps(index, indent=1))
    print('CODE_ACC', json.dumps({'mode': tag,
                                  'agent': (hit_a / max(frames, 1)).round(4).tolist(),
                                  'user': (hit_u / max(frames, 1)).round(4).tolist()}))
    print('EVAL_DONE', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('train', 'eval'))
    parser.add_argument('--run-name', default='duplex_v7')
    parser.add_argument('--steps', type=int, default=40000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--train-windows', type=int, default=0)
    parser.add_argument('--cache-root', default=None)
    parser.add_argument('--eval-root', default=None)
    parser.add_argument('--text-source', default='emb', choices=('emb', 'hidden'))
    parser.add_argument('--hidden-root', default=None,
                        help='window-level hidden sidecar dir (train split)')
    parser.add_argument('--hidden-root-eval', default=None)
    parser.add_argument('--dim', type=int, default=DIM)
    parser.add_argument('--tlayers', type=int, default=4)
    parser.add_argument('--dlayers', type=int, default=4)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--c0-weight', type=float, default=10.0)
    parser.add_argument('--user-weight', type=float, default=0.3)
    parser.add_argument('--text-dropout', type=float, default=0.1)
    parser.add_argument('--word-dropout', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save-every', type=int, default=5000)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--tf', action='store_true')
    args = parser.parse_args()
    if args.mode == 'train':
        train(args)
    else:
        eval_run(args)
