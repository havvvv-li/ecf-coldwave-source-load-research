"""P-Opt uses unchanged original P modules and state-dict names."""
from p_models import ProcessModel
SPECS = {f'O{i}': dict(base_arm=('P0' if i == 0 else 'P3' if i < 4 else 'P4'),
    freeze_base=i in (1,4), base_lr=0. if i in (1,4) else 1e-4,
    process_lr=1e-3, anchor_weight=.1 if i in (3,6) else 0.) for i in range(7)}
ARMS = tuple(SPECS)
def build_model(arm):
    spec = SPECS[arm]
    model = ProcessModel(spec['base_arm'])
    model.popt_arm = arm
    if spec['freeze_base']:
        model.base.requires_grad_(False)
    return model
