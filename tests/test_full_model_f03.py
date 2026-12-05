"""CPU numerical and integration checks for the actual full-model objective."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from tools.fpem_full_model_f03 import (fit_full_model_f03, full_model_f03_objective,
                                        load_full_f03, predict_full_f03, _math_attention)


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(1, 2)
        self.head = nn.Linear(2, 1)
        self.unused = nn.Parameter(torch.ones(2))

    def forward(self, x, mark):
        return self.head(torch.tanh(self.encoder(x)))


class TestFullModelF03(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_second_order_exact_environment_gradient(self):
        # Independent reference: for a scalar two-layer product, dR/dw1 and
        # dR/dw2 admit closed form, including the mixed second derivatives.
        w1 = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
        w2 = torch.tensor(-.2, dtype=torch.float64, requires_grad=True)
        unused = torch.tensor(.5, dtype=torch.float64, requires_grad=True)
        q = torch.tensor([[.8,.2],[.3,.7],[.4,.6]], dtype=torch.float64, requires_grad=True)
        x = torch.tensor([1.,-2.,.5],dtype=torch.float64)
        y = torch.tensor([.2,.7,-.4],dtype=torch.float64,requires_grad=True)
        pred = w1*w2*x
        loss,mse,pen = full_model_f03_objective(pred[:,None,None],y[:,None,None],q,[w1,w2,unused],.3)
        err = pred-y.detach()
        derivative = ((q.detach()*(2.*err*x)[:,None]).sum(0)/q.detach().sum(0))
        exact = err.square().mean() + .3*(derivative.square()*(w1.square()+w2.square())).mean()
        actual_grad = torch.autograd.grad(loss,[w1,w2,unused],allow_unused=True,retain_graph=True)
        expected_grad = torch.autograd.grad(exact,[w1,w2],retain_graph=True)
        torch.testing.assert_close(loss,exact)
        torch.testing.assert_close(mse,err.square().mean())
        torch.testing.assert_close(pen,(derivative.square()*(w1.square()+w2.square())).mean())
        for a,b in zip(actual_grad[:2],expected_grad):
            torch.testing.assert_close(a,b)
        self.assertIsNone(actual_grad[2]); self.assertIsNone(q.grad); self.assertIsNone(y.grad)

    def test_fit_frozen_a0_and_actual_safe_interpolation(self):
        a0 = _Toy().eval().requires_grad_(False)
        x = torch.randn(8,3,1)
        mark = torch.zeros_like(x)
        with torch.no_grad(): baseline = a0(x,mark)
        before = {k:v.clone() for k,v in a0.state_dict().items()}
        train = TensorDataset(x,baseline+.7,mark,mark)
        bad_val = TensorDataset(x,baseline,mark,mark)
        good_val = TensorDataset(x,baseline+.7,mark,mark)
        ids = {"A":np.arange(8),"val":np.arange(8)}
        q = {"A":np.tile([.35,.65],(8,1))}
        cli = SimpleNamespace(seed=5,batch_size=4,epochs=2,head_lrs=".015",
                              lambda_values=".001",selection_split="val",
                              f03_full_alphas="0,.25,.5,1",num_workers=0)
        with tempfile.TemporaryDirectory() as folder:
            state,info = fit_full_model_f03(cli,a0,{"A":train,"val":bad_val},ids,q,"cpu",
                                             Path(folder)/"fallback",pred_len=3)
            self.assertEqual(info["selected"]["alpha"],0.)
            for k,v in state.items(): torch.testing.assert_close(v,before[k],rtol=0,atol=0)
            selected,info = fit_full_model_f03(cli,a0,{"A":train,"val":good_val},ids,q,"cpu",
                                                Path(folder)/"learn",pred_len=3)
            self.assertGreater(info["selected"]["alpha"],0.)
            self.assertLess(info["selected"]["selection_mse"],info["anchor_selection_mse"])
            self.assertNotEqual(torch.sum((selected["encoder.weight"]-before["encoder.weight"]).abs()).item(),0.)
            self.assertNotEqual(torch.sum((selected["head.weight"]-before["head.weight"]).abs()).item(),0.)
            self.assertIn("unused",info["selected"]["unused_legacy_parameters"])
            f03 = load_full_f03(a0,selected)
            self.assertTrue(not f03.training and all(not p.requires_grad for p in f03.parameters()))
            prediction = predict_full_f03(f03,good_val,np.arange(8),"cpu",3,3)
            np.testing.assert_allclose(prediction,f03(x,mark).numpy(),atol=1e-7)
            # Mutating future labels must not affect the prediction helper.
            prediction_other = predict_full_f03(f03,bad_val,np.arange(8),"cpu",3,3)
            np.testing.assert_array_equal(prediction,prediction_other)
            self.assertTrue((Path(folder)/"learn"/"search.json").is_file())
        self.assertTrue(not a0.training and all(not p.requires_grad for p in a0.parameters()))
        for k,v in a0.state_dict().items(): torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_three_real_backbones_full_second_order(self):
        import pandas as pd
        from tools.fpem_tslib_data import A0Forecast, config_args
        from tools.run_fpem import parse_args
        from utils.fpem_artifacts import ArtifactKey
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); t=np.arange(256)
            pd.DataFrame({"date":pd.date_range("2020-01-01",periods=len(t),freq="10min"),
                          "c1":np.sin(t/9),"OT":np.cos(t/7)+2}).to_csv(root/"weather.csv",index=False)
            for backbone in ("patchtst","itransformer","moderntcn"):
                for exog in (False,True):
                    with self.subTest(backbone=backbone,exog=exog):
                        cli=parse_args(["--backbone",backbone,"--dataset","Weather","--pred-len","8",
                                        "--exog","on" if exog else "off","--gpu","-1","--run-id","full_test",
                                        "--root-path",str(root)])
                        key=ArtifactKey(backbone,"Weather",8,exog,2021)
                        cfg=dict(backbone=backbone,dataset_name="Weather",pred_len=8,seq_len=32,
                                 data_class="custom",root_path=str(root),data_path="weather.csv",target="OT",freq="10min",
                                 seed=2021,enc_in=2,batch_size=4,d_model=16,d_ff=32,n_heads=2,e_layers=1,dropout=0.,
                                 modern_tcn_large_size=7,modern_tcn_small_size=3)
                        model=A0Forecast(config_args(cfg,key,cli)).eval().requires_grad_(False)
                        clone=load_full_f03(model,model.state_dict()).train().requires_grad_(True)
                        x=torch.randn(4,32,2); marks=torch.randn(4,32,4)
                        truth=torch.randn(4,8,2); weights=torch.tensor([[.2,.8],[.7,.3],[.6,.4],[.5,.5]])
                        with _math_attention():
                            prediction=clone(x,marks)
                            loss,_,penalty=full_model_f03_objective(prediction,truth,weights,list(clone.parameters()),.0001)
                            loss.backward()
                        self.assertTrue(torch.isfinite(loss) and torch.isfinite(penalty))
                        self.assertTrue(clone.core.head_linear.weight.grad is not None)
                        encoder_grads = [p.grad for name,p in clone.named_parameters() if p.grad is not None
                                         and name.startswith(("core.encoder.","core.modern_tcn_backbone.","core.patch_embedding.","core.inverted_embedding."))]
                        self.assertTrue(encoder_grads)
                        self.assertTrue(any(g.abs().sum()>0 for g in encoder_grads))

    def test_small_alpha_can_win_even_when_trained_endpoint_loses(self):
        class Scale(nn.Module):
            def __init__(self):
                super().__init__(); self.weight=nn.Parameter(torch.zeros(()))
            def forward(self,x,mark): return x*self.weight
        a0=Scale().eval().requires_grad_(False)
        x=torch.ones(4,1,1); m=torch.zeros_like(x)
        train=TensorDataset(x,x*2,m,m); val=TensorDataset(x,x*.25,m,m)
        cli=SimpleNamespace(seed=1,batch_size=4,epochs=1,head_lrs="1",lambda_values=".1",
                            selection_split="val",f03_full_alphas="0,.25,.5,1")
        ids={"A":np.arange(4),"val":np.arange(4)}
        with tempfile.TemporaryDirectory() as folder:
            state,info=fit_full_model_f03(cli,a0,{"A":train,"val":val},ids,
                    {"A":np.full((4,2),.5)},"cpu",Path(folder)/"overshoot",pred_len=1)
            picked=info["selected"]
            self.assertGreater(picked["uninterpolated_selection_mse"],info["anchor_selection_mse"])
            self.assertEqual(picked["alpha"],.25)
            self.assertEqual(picked["training_candidate_epoch"],1)
            self.assertLess(picked["selection_mse"],info["anchor_selection_mse"])
            torch.testing.assert_close(state["weight"],torch.tensor(.25))


if __name__ == '__main__': unittest.main()
