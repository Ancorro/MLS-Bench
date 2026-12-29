_TEMPLATE = """\
@torch.no_grad()
def sample_dbim(
    denoiser,
    diffusion,
    x,
    ts,
    eta=1.0,
    mask=None,
    seed=None,
    **kwargs,
):
    # =================================================================================
    # 🚨 CRITICAL CONSTRAINTS - DO NOT IGNORE! 🚨
    # 1. Function Signature: You must NOT modify the function name, arguments, or return structure.
    # 2. Return the actual number of denoiser calls as `nfe`, including initialization.
    #    The incoming schedule has four intervals. The limit is five calls per sample.
    #    Changing the schedule does not change the limit. Call six raises NFE_BUDGET_EXCEEDED.
    # =================================================================================
    
    # TODO: Implement your novel sampling kernel here.
    # Ensure the return structure is: return x, path, nfe, pred_x0, ts, first_noise
    
    raise NotImplementedError("Custom sampler not implemented yet.")
"""
