"""Run a virtual body's signal-time endocrine snapshots through the Qwen weight owner."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from organism import Action, Stimulus
from robot_feeding import Cartridge, Consumption, DockReflex, PumpRobot
from qwen_online import run


def body_stream():
    body=PumpRobot({"K7":Cartridge(12,20,7),"M4":Cartridge(14,8,3)})
    drive=Consumption()
    events=[]
    for tick,figure in ((0,"K7"),(1,"M4"),(4,None),(7,None)):
        action=None
        if figure is not None:
            stimulus=Stimulus(str(tick),tick,figure,("coupling_closed",))
            action=Action("pump-"+str(tick),stimulus.signal_id,figure,DockReflex().respond(stimulus))
        readings=body.step(tick,action)
        state=body.sense()
        excess=drive.deviation("tank",state["tank"]).excess
        # An engineered stress proxy and metabolic signals in arbitrary units.
        # Only the target rows and sensitivities declared below can affect Qwen.
        levels={"h055":min(1.,excess/14), "h088":min(1.,drive.deviation("energy",state["energy"]).shortage/20),
                "h102":min(1.,sum(max(0,m.after-m.before) for m in readings if m.channel=="energy")/20)}
        events.append(dict(tick=tick,body=state,levels=levels,
                           prompt=f"Tank {state['tank']}. Reserve {state['energy']}. A: inspect. B: wait. Answer:"))
    return events


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-model")
    parser.add_argument("--neutral",action="store_true",help="Replay the same inputs with no plasticity receptors")
    args=parser.parse_args()
    events=body_stream()
    rules=[] if args.neutral else [dict(hormone="h055",rows=list(range(8)),strengthen=-.5,weaken=.25)]
    print(json.dumps({"body_stream":events,"receptors":rules}),flush=True)
    with TemporaryDirectory() as d:
        path=Path(d)/"profile.json"
        path.write_text(json.dumps(dict(levels=[e["levels"] for e in events],receptors=rules)),encoding="utf-8")
        run(SimpleNamespace(local_model=args.local_model,signal=[e["prompt"] for e in events],
                            hormone_profile=path,save_model=None))
