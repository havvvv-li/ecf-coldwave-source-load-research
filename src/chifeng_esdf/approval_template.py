"""Emit exact pending scope. The researcher must supply the approved status separately."""
import argparse
import json
from identity import abc_scope, identity, setup_scope

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("ESDF_ABC_PIPELINE","ESDF_SETUP_FREEZE","DIFFUSION_TRAINING",
                                         "GENERATION","QUALITY","FORECAST_AUGMENT"))
    parser.add_argument("--scope",default="{}",help="JSON object, or @path to a JSON object")
    parser.add_argument("--root")
    args = parser.parse_args()
    if args.scope.startswith("@"):
        from identity import read_json
        scope = read_json(args.scope[1:])
    else:
        scope = json.loads(args.scope)
    if args.stage=="ESDF_ABC_PIPELINE":
        if not args.root:
            parser.error("--root is required for ESDF_ABC_PIPELINE")
        scope=abc_scope(args.root)
    if args.stage=="ESDF_SETUP_FREEZE":
        scope=setup_scope()
    if not isinstance(scope,dict):
        raise ValueError("Scope must be a JSON object")
    print(json.dumps(dict(status="PENDING_JOINT_REVIEW",identity=identity(),scope=scope),indent=2))
