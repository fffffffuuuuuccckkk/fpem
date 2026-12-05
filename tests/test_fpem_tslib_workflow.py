"""Small CPU interface checks; no dataset download or model training."""
import pathlib
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from tools.run_fpem import parse_args, point_wrapper, main
from tools.fpem_tslib_data import A0Forecast, config_args, datasets_and_loaders
from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry
from utils.fpem_evaluation import evaluate_forecasts


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        t = np.arange(320)
        pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(t), freq="10min"),
                      "c1":np.sin(t/9), "OT":2+np.cos(t/13)}).to_csv(
                      self.root/"weather.csv", index=False)
        torch.set_num_threads(1)

    def settings(self, backbone, exog):
        cli = parse_args(["--backbone",backbone,"--dataset","Weather","--pred-len","8",
                          "--exog","on" if exog else "off","--run-id","source",
                          "--gpu","-1","--root-path",str(self.root)])
        key = ArtifactKey(backbone,"Weather",8,exog,2021)
        cfg = dict(backbone=backbone,dataset_name="Weather",pred_len=8,seq_len=32,
                   data_class="custom",root_path=str(self.root),data_path="weather.csv",
                   target="OT",freq="10min",seed=2021,enc_in=2,batch_size=4,
                   d_model=16,d_ff=32,n_heads=2,e_layers=1,dropout=0.,
                   modern_tcn_large_size=7,modern_tcn_small_size=3)
        return cli,key,cfg,config_args(cfg,key,cli)

    def test_three_backbones_restore_full_output(self):
        for backbone in ("patchtst","itransformer","moderntcn"):
            for exog in (False,True):
                with self.subTest(backbone=backbone,exog=exog):
                    _,_,_,args=self.settings(backbone,exog)
                    model=A0Forecast(args).eval()
                    base,_,loader=datasets_and_loaders(args,"test")
                    x,y,mark,y_mark=next(iter(loader))
                    x,mark=x.float(),mark.float()
                    bundle=dict(schema="fpem_ablation_stage_v1",variant="F03",
                                A0_sha256="a"*64,
                                components={"head":model.core.head_linear.state_dict()})
                    with torch.no_grad():
                        prediction=model(x,mark)
                        replay=point_wrapper(model,bundle,"a"*64,torch.device("cpu"))
                        result=replay(x,mark)
                    self.assertEqual(prediction.shape,(len(x),8,2))
                    torch.testing.assert_close(result,prediction,rtol=1e-4,atol=1e-5)

    def test_registry_replay_uses_full_tslib_test(self):
        cli,key,cfg,args=self.settings("patchtst",False)
        registry=ArtifactRegistry(self.root/"registry")
        model=A0Forecast(args).eval()
        a0=registry.publish_a0(key,"a0_source",lambda path:torch.save(
            {"format":"fpem_tslib_a0_v1","arm":"baseline","model_config":cfg,
             "state_dict":model.core.state_dict()},path),make_preferred=True)
        bundle=dict(schema="fpem_ablation_stage_v1",variant="F03",A0_sha256=a0.sha256,
                    components={"head":model.core.head_linear.state_dict()},
                    provenance={},selection={})
        registry.publish_variant(key,"heads","F03",lambda path:torch.save(bundle,path),
            a0_checkpoint=a0.checkpoint,a0_sha256=a0.sha256,inference_ready=True,
            materialize_dependencies=False)
        main(["--backbone","patchtst","--dataset","Weather","--pred-len","8","--exog","off",
              "--gpu","-1","--root-path",str(self.root),"--registry",str(registry.root),
              "--run-id","reeval","--source-run","heads","--mode","test","--point-protocol","legacy","--variants","A0","F03"])
        path=registry.variant_dir(key,"reeval","F03")/"test"
        pred,true=np.load(path/"pred.npy"),np.load(path/"true.npy")
        base,_,_=datasets_and_loaders(args,"test")
        self.assertEqual(len(pred),len(base))
        expected=evaluate_forecasts(pred,true)
        metrics=np.load(path/"metrics.npy")
        np.testing.assert_allclose(metrics[:2],[expected["mae"],expected["mse"]],rtol=1e-5)
        self.assertNotIn("crps",expected)

    def test_crps_is_optional_and_computed_from_draws(self):
        truth=np.zeros((1,1,1),np.float32)
        draws=np.array([-1.,1.],np.float32).reshape(2,1,1,1)
        self.assertNotIn("crps",evaluate_forecasts(truth,truth))
        self.assertAlmostEqual(evaluate_forecasts(truth,truth,draws)["crps"],.5)


if __name__=="__main__":
    unittest.main()
