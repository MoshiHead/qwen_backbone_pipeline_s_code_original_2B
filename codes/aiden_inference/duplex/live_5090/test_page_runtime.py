"""Browser protocol regression checks (pure Node; skipped when node is absent)."""
from pathlib import Path
import json
import shutil
import subprocess
import unittest

HERE = Path(__file__).resolve().parent


def _page_script() -> str:
    html = (HERE / 'page.html').read_text(encoding='utf-8')
    return html.split('<script>', 1)[1].split('</script>', 1)[0]


MOCK_PREFIX = r'''
function el(){const e={style:{},className:'',textContent:'',children:[],
  appendChild(c){c.parent=e;this.children.push(c);},
  append(...cs){for(const c of cs)this.appendChild(c);},
  remove(){if(e.parent){const i=e.parent.children.indexOf(e);if(i>=0)e.parent.children.splice(i,1);}},
  addEventListener(){},getContext(){return {};},stop(){}};return e;}
const elements=new Map();
global.document={getElementById(id){if(!elements.has(id))elements.set(id,el());return elements.get(id);},createElement:el};
global.window=global;global.location={protocol:'http:',host:'localhost'};
let scheduled=0,micRequests=0;
global.setTimeout=()=>1;global.clearTimeout=()=>{};
global.WebSocket=class {constructor(){this.readyState=1;}send(){};};
global.navigator={mediaDevices:{async getUserMedia(){micRequests++;return {};}}};
'''

CHECK_SUFFIX = r'''
(async()=>{
 ac={state:'running',currentTime:0,resume:async()=>{},
     createMediaStreamSource(){return {connect(){}};},
     createScriptProcessor(){return {connect(){},disconnect(){}};},destination:{},
     createBuffer(c,n,r){return {duration:n/r,copyToChannel(){}};},
     createBufferSource(){return {connect(){},start(){scheduled++;},disconnect(){},stop(){}};}};
 playPcm24(new Uint8Array([1,0]),1,1);
 let trackStopped=false;micStream={getTracks(){return [{stop(){trackStopped=true;}}];}};
 current=3;ws.onclose();connect();ws.onopen();
 playPcm24(new Uint8Array([1,0]),1,2);
 const beforeMic=micStream;
 await startMic();
 const reconnect={current,stopped,additionalScheduled:scheduled-1,micRequests,
   trackStopped,micReplaced:beforeMic!==micStream&&micRequests===1};
 await ws.onmessage({data:JSON.stringify({type:'partial',response_id:2,epoch:1,text:'NEW partial'})});
 await ws.onmessage({data:JSON.stringify({type:'reply',response_id:1,epoch:1,text:'OLD final'})});
 const before=[...log.children].filter(x=>x.className==='a').map(x=>x.textContent);
 await ws.onmessage({data:JSON.stringify({type:'reply',response_id:2,epoch:1,text:'NEW final'})});
 const after=[...log.children].filter(x=>x.className==='a').map(x=>x.textContent);
 console.log(JSON.stringify({reconnect,textBefore:before,textAfter:after}));
})();
'''


class BrowserRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = shutil.which('node')
        if not cls.node:
            raise unittest.SkipTest('node is not installed')
        src = MOCK_PREFIX + _page_script() + CHECK_SUFFIX
        proc = subprocess.run([cls.node], input=src, text=True,
                              capture_output=True, timeout=15)
        if proc.returncode != 0:
            raise RuntimeError('node check failed: ' + proc.stderr)
        cls.result = json.loads(proc.stdout)

    def test_reconnect_resynchronizes_epoch_and_restarts_microphone(self):
        got = self.result['reconnect']
        self.assertEqual(got['current'], 0)
        self.assertEqual(got['stopped'], 0)
        self.assertEqual(got['additionalScheduled'], 1)
        self.assertEqual(got['micRequests'], 1)
        self.assertTrue(got['trackStopped'])
        self.assertTrue(got['micReplaced'])

    def test_older_reply_cannot_overwrite_newer_partial(self):
        self.assertEqual(self.result['textBefore'], ['NEW partial'])
        self.assertEqual(self.result['textAfter'], ['NEW final'])


if __name__ == '__main__':
    unittest.main()
