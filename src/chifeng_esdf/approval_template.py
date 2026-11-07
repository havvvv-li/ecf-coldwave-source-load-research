"""Emit exact pending scope. The researcher must supply the approved status separately."""
import argparse
import json
from identity import identity

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("FORECAST_SELECT","FREEZE_L","DIFFUSION_TRAINING",
                                         "GENERATION","QUALITY","FORECAST_AUGMENT"))
    parser.add_argument("--scope",default="{}",help="JSON object, or @path to a JSON object")
    args = parser.parse_args()
    if args.scope.startswith("@"):
        from identity import read_json
        scope = read_json(args.scope[1:])
    else:
        scope = json.loads(args.scope)
    if not isinstance(scope,dict):
        raise ValueError("Scope must be a JSON object")
    print(json.dumps(dict(status="PENDING_JOINT_REVIEW",identity=identity(),scope=scope),indent=2))

