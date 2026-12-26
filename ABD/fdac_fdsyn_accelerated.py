"""CUDA graph replay for the existing matched FDSyn training kernel."""

import torch
from torch import nn

from fdac_ti_b08 import BATCH_SIZE, Study, batch_logits, make_model


class _Forward(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, bold, fc, mask):
        return batch_logits(self.model, bold, fc, mask)


def _capture(model, inputs):
    random_state = torch.cuda.get_rng_state(inputs[0].device)
    buffers = [(value, value.detach().clone()) for value in model.buffers()]
    caller = torch.cuda.make_graphed_callables(_Forward(model), inputs, num_warmup_iters=3)
    with torch.no_grad():
        for live, prior in buffers:
            live.copy_(prior)
    torch.cuda.set_rng_state(random_state, inputs[0].device)
    return caller


class GraphedFDSyn(Study):
    """Preserve forward/backward, seed, loader and optimizer while replaying fixed batches."""

    def __init__(self, raw, upstream, device, kernel="batched"):
        super().__init__(raw, upstream, device, kernel)
        if self.device.type != "cuda" or kernel != "batched":
            raise ValueError("Captured FDSyn requires the CUDA batched kernel")
        self._captured = None
        self._training = False

    def fit(self, *args, **kwargs):
        self._training = True
        self._captured = None
        try:
            return super().fit(*args, **kwargs)
        finally:
            self._captured = None
            self._training = False

    def predict(self, model, ids, bold=None):
        if not (self._training and model.training and bold is None and len(ids)==BATCH_SIZE):
            return super().predict(model,ids,bold)
        inputs = self.bold[ids], self.fc[ids], self.mask[ids]
        if self._captured is None:
            self._captured = _capture(model,inputs)
        return self._captured(*inputs)


def verify_capture(study, source, labels, seed=8642):
    """Compare logits and updated parameters with the original kernel on varied real batches."""
    if len(source) < 16 or len(source) != len(labels):
        raise ValueError("Capture verification needs at least 16 aligned source scans")
    picks = torch.Generator().manual_seed(seed+1)
    order = torch.randperm(len(source),generator=picks).tolist()
    ids = [torch.tensor([int(source[k]) for k in order[i:i+BATCH_SIZE]],device=study.device)
           for i in range(0,16,BATCH_SIZE)]
    target = [torch.tensor([int(labels[k]) for k in order[i:i+BATCH_SIZE]],device=study.device)
              for i in range(0,16,BATCH_SIZE)]
    weights = torch.tensor([.8,1.2],device=study.device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    def replay(capture):
        model = make_model(study.model_type,seed,study.device)
        optimizer = torch.optim.Adam(model.parameters(),lr=.00003)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0003,epochs=4,steps_per_epoch=len(ids),
                                                       pct_start=.2,div_factor=10,final_div_factor=1000)
        first = ids[0]
        caller = (_capture(model,(study.bold[first],study.fc[first],study.mask[first])) if capture else _Forward(model))
        outputs = []
        for _ in range(4):
            for index, y in zip(ids,target,strict=True):
                optimizer.zero_grad(set_to_none=True)
                z = caller(study.bold[index],study.fc[index],study.mask[index])
                criterion(z,y).backward()
                optimizer.step()
                scheduler.step()
                outputs.append(z.detach().clone())
        return torch.stack(outputs), model.state_dict()

    reference, params = replay(False)
    captured, other = replay(True)
    torch.testing.assert_close(reference,captured,rtol=3e-5,atol=5e-6)
    for name in params:
        torch.testing.assert_close(params[name],other[name],rtol=3e-5,atol=5e-6)
    return {"updates":int(len(reference)), "uses_real_source_only":True,
            "logit_max_absolute":(reference-captured).abs().max().item(),
            "parameter_or_buffer_max_absolute":max((params[k]-other[k]).abs().max().item() for k in params)}
