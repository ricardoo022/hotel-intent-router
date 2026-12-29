import json
import sys

from hotel_router import newset as ns
from hotel_router.blindcall import Journal


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "situations":
        print(f"situations: {len(ns.make_situations(Journal(ns.JOURNAL)))}")
    elif cmd == "write":
        ref, others = ns._inputs()
        msgs, replaced = ns.write_messages(Journal(ns.JOURNAL), ns.load_situations(), ref, others)
        print(f"messages: {len(msgs)}, replaced: {replaced}")
    elif cmd == "label":
        print(json.dumps(ns.build_outputs(allow_calls=True)[3]["label_agreement"], sort_keys=True))
    elif cmd == "freeze":
        print(json.dumps(ns.freeze()["counts"], sort_keys=True))
    elif cmd == "check":
        same, meta = ns.freeze(check=True)
        print("check:", "same" if same else "DIFFERENT", json.dumps(meta["counts"], sort_keys=True))
        return 0 if same else 1
    return 0 if cmd in {"situations", "write", "label", "freeze"} else 2


if __name__ == "__main__":
    sys.exit(main())
