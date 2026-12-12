"""Model-side training objectives and stage policies."""
from .objectives import stage1_joint_loss,build_mtp_targets,stage2_awaken_loss
__all__=["stage1_joint_loss","build_mtp_targets","stage2_awaken_loss"]
