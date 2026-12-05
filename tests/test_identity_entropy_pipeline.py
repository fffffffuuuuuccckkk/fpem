"""CPU contracts for the new forward F03 -> entropy R3 protocol."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.predictive_env.entropy_weighted_r3 import entropy_weighted_r3_loss, normalized_environment_entropy
from tools.fpem_identity_entropy_stages import (teacher_from_record, run_identity_entropy_stages,
                                               IdentityEntropyPredictor)
from tools.run_fpem import parse_args


class IdentityEntropyPipelineTest(unittest.TestCase):
    def test_exact_gradient_and_no_point_router_gradients(self):
        inv = torch.zeros(2, 4, 2, requires_grad=True)
        truth = torch.ones_like(inv).requires_grad_()
        delta = torch.full_like(inv, .25).requires_grad_()
        q = torch.tensor([[1., 0., 0.], [1/3, 1/3, 1/3]], requires_grad=True)
        torch.testing.assert_close(normalized_environment_entropy(q), torch.tensor([0., 1.]))
        loss, _ = entropy_weighted_r3_loss(delta, inv, truth, q, 2.)
        self.assertAlmostEqual(float(loss), (.75**2+2*.25**2)/2, places=6)
        loss.backward()
        self.assertIsNone(inv.grad); self.assertIsNone(truth.grad); self.assertIsNone(q.grad)
        self.assertTrue((delta.grad[0]<0).all()); self.assertTrue((delta.grad[1]>0).all())

    def test_full_tensor_is_official_default_and_forward(self):
        from unittest.mock import patch
        base = ["--backbone","iTransformer","--dataset","ETTm1","--pred-len","96","--run-id","new"]
        self.assertEqual(parse_args(base+["--variants","F03+R3"]).variants,("F03+R3",))
        self.assertEqual(parse_args(base).point_protocol,"identity_entropy")
        self.assertEqual(parse_args(base).f03_scope,"full")
        self.assertEqual(parse_args(base).r3_weighting,"collision")
        self.assertEqual(parse_args(base).flow_family,"environment_gaussian_prior")
        with patch.dict("os.environ",{"FPEM_ALLOW_LEGACY_EIIL":"0"}):
            with self.assertRaises(SystemExit):
                parse_args(base+["--point-protocol","legacy"])
        with patch.dict("os.environ",{"FPEM_ALLOW_LEGACY_EIIL":"1"}):
            self.assertEqual(parse_args(base+["--point-protocol","legacy","--variants","F03+R3"]).variants,("R3+F03",))
        self.assertEqual(parse_args(base+["--point-protocol","identity_entropy","--variants","F03+R3"]).variants,("F03+R3",))

    def test_new_bundle_zero_correction_parity_all_backbones(self):
        import pandas as pd
        from models.predictive_env.eiil3_linear_correction import EnvironmentLinearCorrection
        from models.predictive_env.identity_tensor_eiil import SampleHistoryRouter, router_checkpoint
        from tools.run_fpem import point_wrapper
        from tools.fpem_tslib_data import A0Forecast, config_args, datasets_and_loaders
        from utils.fpem_artifacts import ArtifactKey
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); t=np.arange(256)
            pd.DataFrame({"date":pd.date_range("2020-01-01",periods=len(t),freq="10min"),
                "c1":np.sin(t/9),"OT":np.cos(t/7)+2}).to_csv(root/"weather.csv",index=False)
            for backbone in ("patchtst","itransformer","moderntcn"):
                for exog in (False,True):
                    with self.subTest(backbone=backbone,exog=exog):
                        cli=parse_args(["--backbone",backbone,"--dataset","Weather","--pred-len","8",
                            "--exog","on" if exog else "off","--gpu","-1","--run-id","parity","--root-path",str(root)])
                        key=ArtifactKey(backbone,"Weather",8,exog,2021)
                        cfg=dict(backbone=backbone,dataset_name="Weather",pred_len=8,seq_len=32,
                                data_class="custom",root_path=str(root),data_path="weather.csv",target="OT",freq="10min",
                                seed=2021,enc_in=2,batch_size=4,d_model=16,d_ff=32,n_heads=2,e_layers=1,dropout=0.,
                                modern_tcn_large_size=7,modern_tcn_small_size=3)
                        model=A0Forecast(config_args(cfg,key,cli)).eval()
                        _,_,loader=datasets_and_loaders(config_args(cfg,key,cli),"test")
                        x,y,mark,_=next(iter(loader)); x=x.float(); mark=mark.float()
                        r3=EnvironmentLinearCorrection(8+75,8)
                        bundle=dict(schema="fpem_identity_entropy_v1",variant="F03+R3",channels=2,A0_sha256="fixed",
                              components={"head":model.core.head_linear.state_dict(),"r3":r3.state_dict(),
                                          "router":router_checkpoint(SampleHistoryRouter())})
                        wrapped=point_wrapper(model,bundle,"fixed",torch.device("cpu"))
                        with torch.no_grad():
                            torch.testing.assert_close(wrapped(x,mark),model(x,mark),rtol=1e-4,atol=1e-5)

    def test_forward_train_and_checkpoint_replay(self):
        torch.set_num_threads(1)
        rng = np.random.RandomState(1)
        c, t, d = 2, 6, 4
        head = {"weight":torch.from_numpy(rng.randn(t,d).astype(np.float32)*.1),
                "bias":torch.zeros(t)}
        def record(n):
            x = rng.randn(n*c,d).astype(np.float32)
            ratio = np.ones((n*c,1),np.float32)
            a0 = x @ head["weight"].numpy().T
            key = rng.randn(n*c,64).astype(np.float32)
            return {"design":x,"a0":a0,"y":a0+.2*key[:,:t],"key":key,
                    "shift":np.full((n*c,1),2.,np.float32),"ratio":ratio,
                    "channel":np.tile(np.arange(c),n),"start":np.repeat(np.arange(n),c)}
        rec = {"A":record(30),"val":record(12),"test":record(12)}
        with tempfile.TemporaryDirectory() as fold:
            cli = SimpleNamespace(output=Path(fold),gpu=-1,seed=3,epochs=1,batch_size=12,
                head_lrs="0.001",lambda_values="0.01",variation_lrs="0.001",
                r3_entropy_lambdas="0.1",router_epochs=1,router_lr=.01,eiil_steps=3,
                eiil_lr=.1,eiil_balance=1.,selection_split="val")
            q, _ = teacher_from_record(rec["A"],c,cli)
            self.assertEqual(q.shape,(30,3))
            bundles = run_identity_entropy_stages(cli,rec,{"A0_sha256":"fixed"},head,q,c,
                ("A0","F03","R3","F03+R3","R3trick","shuffle"))
            self.assertEqual(len(bundles),6)
            predictor = IdentityEntropyPredictor(bundles["F03+R3"],a0_sha256="fixed")
            out = predictor.details(rec["test"],experts=True)
            self.assertEqual(out["q"].shape,(12,3))
            self.assertEqual(out["experts"].shape,(12*c,3,t))
            np.testing.assert_allclose(out["point"],out["invariant"]+out["correction"],atol=1e-7)
            np.testing.assert_allclose(out["correction"],(np.repeat(out["q"],c,axis=0)[...,None]*out["experts"]).sum(1),atol=1e-7)
            reference = IdentityEntropyPredictor(bundles["F03"],a0_sha256="fixed").predict(rec["test"])
            np.testing.assert_allclose(out["invariant"],reference,atol=1e-7)
            no_truth = {key:value for key,value in rec["test"].items() if key!="y"}
            np.testing.assert_allclose(predictor.predict(no_truth),out["point"],atol=1e-7)
            with self.assertRaises(ValueError):
                IdentityEntropyPredictor(bundles["F03+R3"],a0_sha256="wrong")

    def test_unified_registry_train_and_tslib_test_replay(self):
        import pandas as pd
        from tools.run_fpem import main
        from tools.fpem_tslib_data import A0Forecast, config_args, datasets_and_loaders
        from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); series = np.arange(240)
            pd.DataFrame({"date":pd.date_range("2020-01-01",periods=len(series),freq="10min"),
                          "c1":np.sin(series/9),"OT":np.cos(series/7)+2}).to_csv(root/"weather.csv",index=False)
            base = ["--backbone","PatchTST","--dataset","Weather","--pred-len","8","--gpu","-1",
                    "--root-path",str(root),"--registry",str(root/"registry"),"--env-num","2",
                    "--f03-scope","head","--r3-weighting","entropy",
                    "--variants","F03","R3","F03+R3","--metrics-only"]
            cli = parse_args(base+["--run-id","identity_point"])
            key = ArtifactKey("PatchTST","Weather",8,False,2021)
            cfg = dict(backbone="patchtst",dataset_name="Weather",pred_len=8,seq_len=24,
                       data_class="custom",root_path=str(root),data_path="weather.csv",target="OT",freq="10min",
                       seed=2021,enc_in=2,batch_size=16,d_model=16,d_ff=32,n_heads=2,e_layers=1,dropout=0.)
            args = config_args(cfg,key,cli)
            model = A0Forecast(args).eval()
            registry = ArtifactRegistry(root/"registry")
            registry.publish_a0(key,"a0_source",lambda path:torch.save(
                {"format":"fpem_tslib_a0_v1","arm":"baseline","model_config":cfg,
                 "state_dict":model.core.state_dict()},path),make_preferred=True)
            from unittest.mock import patch
            from tools.fpem_identity_entropy_stages import prepare_environment
            from tools.fpem_tslib_data import extract_split
            import json
            settings=["--epochs","1","--head-lrs","0.0001","--lambda-values","0.01",
                  "--variation-lrs","0.0001","--r3-entropy-lambdas","0.1","--router-epochs","1","--eiil-steps","2"]
            visited=[]; discoveries=[]
            def logged_extract(model,args,split,*extra,**kwargs):
                visited.append(split)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                return extract_split(model,args,split,*extra,**kwargs)
            def train_only(*a,**kw):
                self.assertEqual(visited,["train"])
                discoveries.append(True)
                return prepare_environment(*a,**kw)
            # Do not let Mock.call_args retain memmap references on Windows.
            with patch("tools.fpem_tslib_data.extract_split",new=logged_extract), \
                 patch("tools.fpem_identity_entropy_stages.prepare_environment",new=train_only):
                main(base+["--run-id","identity_point"]+settings)
                self.assertEqual(len(discoveries),1)
            first=json.loads((registry.experiment_dir(key,"identity_point")/"metadata"/"teacher_q.json").read_text())
            artifact=Path(first["artifact_dir"])
            self.assertEqual(artifact.parent.name,"seed_2021")
            with np.load(artifact/"assignments_train.npz",allow_pickle=False) as saved:
                self.assertEqual(saved["q"].shape[1],2)
                np.testing.assert_allclose(saved["q"].sum(1),1.,atol=1e-6)
                self.assertEqual(len(saved["q"]),len(saved["sample_id"]))
            self.assertTrue((artifact/"router.pt").is_file())
            with patch("tools.fpem_identity_entropy_stages.teacher_from_record",side_effect=AssertionError("must reuse teacher")), \
                 patch("models.predictive_env.identity_tensor_eiil.fit_history_router",side_effect=AssertionError("must reuse router")):
                main(base+["--run-id","shared_environment_reuse","--variants","R3"]+settings)
            second=json.loads((registry.experiment_dir(key,"shared_environment_reuse")/"metadata"/"teacher_q.json").read_text())
            self.assertTrue(second["reused"])
            self.assertEqual(first["q_sha256"],second["q_sha256"])
            self.assertEqual(first["router_sha256"],second["router_sha256"])
            main(base+["--run-id","identity_replay","--mode","test","--source-run","identity_point"])
            for name in ("F03","R3","F03+R3"):
                a = registry.variant_dir(key,"identity_point",name)/"test"/"metrics.npy"
                b = registry.variant_dir(key,"identity_replay",name)/"test"/"metrics.npy"
                np.testing.assert_allclose(np.load(a),np.load(b),rtol=1e-6,atol=1e-7)
            base_dataset,_,_=datasets_and_loaders(args,"test")
            metadata=json.loads((registry.variant_dir(key,"identity_point","F03+R3")/"metrics.json").read_text())
            self.assertEqual(metadata["test"]["rows"],len(base_dataset))

    def test_strict_probability_real_loader_and_resume(self):
        import json
        import pandas as pd
        from tools.run_fpem import main
        from utils.fpem_artifacts import ArtifactKey, ArtifactRegistry
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); series=np.arange(1200)
            pd.DataFrame({"date":pd.date_range("2020-01-01",periods=len(series),freq="10min"),
                          "c1":np.sin(series/6),"OT":np.cos(series/11)+2}).to_csv(root/"weather.csv",index=False)
            cfg = dict(backbone="itransformer",dataset_name="Weather",pred_len=8,seq_len=24,
                       data_class="custom",root_path=str(root),data_path="weather.csv",target="OT",freq="10min",
                       seed=2021,enc_in=2,batch_size=16,d_model=16,d_ff=32,n_heads=2,e_layers=1,dropout=0.)
            cfg_path=root/"config.json"; cfg_path.write_text(json.dumps(cfg))
            args=["--backbone","iTransformer","--dataset","Weather","--pred-len","8","--gpu","-1",
                  "--mode","probability","--env-num","2","--a0-config",str(cfg_path),
                  "--root-path",str(root),"--registry",str(root/"registry"),"--run-id","prob",
                  "--a0-epochs","1","--epochs","1","--head-lrs","0.0001","--lambda-values","0.01",
                  "--variation-lrs","0.0001","--r3-entropy-lambdas","0.1","--router-epochs","1","--eiil-steps","2",
                  "--train-stride","8","--val-stride","4","--flow-epochs","1","--flow-lrs","0.0003",
                  "--flow-val-samples","2","--flow-samples","2","--flow-steps","1","--flow-patch-len","4",
                  "--flow-family","environment_mixture"]
            main(args)
            registry=ArtifactRegistry(root/"registry"); key=ArtifactKey("iTransformer","Weather",8,False,2021)
            out=registry.experiment_dir(key,"prob")
            self.assertTrue((out/"complete").exists())
            with np.load(out/"flow_residual_bank.npz",allow_pickle=False) as bank:
                self.assertEqual(bank["r"].shape[1:],(8,2))
                self.assertEqual(bank["q"].shape,(len(bank["r"]),2))
                self.assertGreaterEqual(bank["sample_id"].min(),json.loads((out/"protocol.json").read_text())["parts"]["flow_fit"][0])
            result=json.loads((out/"metrics.json").read_text())
            flow_test=result["flow"]["modes"]["environment_mixture"]["test"]
            self.assertIn("CRPS",flow_test)
            self.assertEqual(flow_test["samples"],4)
            self.assertEqual(flow_test["samples_per_environment"],2)
            self.assertEqual(flow_test["uncertainty"]["rows"],flow_test["rows"])
            self.assertTrue((out/"F03+R3+Flow"/"flow"/"environment_mixture"/"test_uncertainty.csv").is_file())
            self.assertEqual(result["f03_scope"],"full")
            self.assertEqual(result["flow_anchor"],"F03+R3")
            self.assertEqual(result["flow_combination"],"F03+R3+Flow")
            from tools.run_fpem_colab_short_probability import load_trusted
            point=load_trusted(out/"point_bundles.pt")
            self.assertIn("full_model",point["bundles"]["F03+R3"]["components"])
            self.assertTrue((out/"F03+R3"/"metrics.json").is_file())
            point_ref=json.loads((out/"F03+R3"/"metrics.json").read_text())
            self.assertEqual(point_ref["bundle_checkpoint"],"../point_bundles.pt")
            self.assertEqual(point_ref["bundle_key"],"F03+R3")
            # Flow must not change the selected F03+R3 point prediction.
            anchor=next(row for row in result["point"] if row["method"]=="F03+R3" and row["split"]=="test")
            self.assertAlmostEqual(anchor["MSE"],flow_test["point_MSE"],places=5)
            main(args+["--resume"])

            # The Gaussian-prior protocol is the new default. Real TSLib
            # loader, deliberately synthetic observations; 100 TEST draws.
            gaussian_args=args[:-2].copy()
            gaussian_args[gaussian_args.index("--run-id")+1]="prob_gaussian"
            gaussian_args[gaussian_args.index("--flow-samples")+1]="100"
            gaussian_args += ["--save-flow-samples"]
            main(gaussian_args)
            new=registry.experiment_dir(key,"prob_gaussian")
            report=json.loads((new/"metrics.json").read_text())
            scores=report["flow"]["modes"]["gaussian_prior"]["test"]
            self.assertEqual(scores["samples"],100)
            self.assertFalse(set(scores)&{"WIS","PICP_95","MPIW_95","variance_decomposition","interval_note"})
            sample_file=new/"F03+R3+Flow"/"flow"/"gaussian_prior"/"test_samples.npy"
            draws=np.load(sample_file)
            self.assertEqual(draws.shape,(scores["rows"],100,8,2))
            self.assertTrue((new/"F03+R3+Flow"/"flow"/"gaussian_prior"/"gaussian_prior.pt").is_file())
            from tools.fpem_tslib_data import config_args,datasets_and_loaders
            from utils.fpem_evaluation import empirical_crps
            gaussian_cli=parse_args(gaussian_args)
            base,_,_=datasets_and_loaders(config_args(cfg,key,gaussian_cli),"test")
            true=np.stack([base[i][1][-8:] for i in range(len(base))])
            self.assertAlmostEqual(scores["CRPS"],empirical_crps(draws.transpose(1,0,2,3),true),places=6)
            new_anchor=next(row for row in report["point"] if row["method"]=="F03+R3" and row["split"]=="test")
            self.assertAlmostEqual(new_anchor["MSE"],scores["point_MSE"],places=5)
            self.assertAlmostEqual(new_anchor["MSE"],anchor["MSE"],places=5)
            main(gaussian_args+["--resume"])

            # Flow-only is a true modular ablation: no F03 or R3 is fitted,
            # but the same history-only Router still conditions Flow.
            for point_anchor,combination,components in (("A0","Flow",{"router"}),
                    ("F03","F03+Flow",{"router","full_model"}),("R3","R3+Flow",{"router","r3"})):
                only_args=gaussian_args.copy(); only_args.remove("--save-flow-samples")
                run="prob_flow_"+point_anchor
                only_args[only_args.index("--run-id")+1]=run
                main(only_args+["--flow-anchor",point_anchor])
                only=registry.experiment_dir(key,run)
                only_report=json.loads((only/"metrics.json").read_text())
                only_bundles=load_trusted(only/"point_bundles.pt")["bundles"]
                self.assertEqual(set(only_bundles),{"A0",point_anchor})
                self.assertEqual(set(only_bundles["A0"]["components"]),{"router"})
                self.assertEqual(set(only_bundles[point_anchor]["components"]),components)
                self.assertEqual(only_report["flow_combination"],combination)
                self.assertTrue((only/combination/"flow"/"gaussian_prior"/"gaussian_prior.pt").is_file())
                only_anchor=next(row for row in only_report["point"] if row["method"]==point_anchor and row["split"]=="test")
                self.assertAlmostEqual(only_anchor["MSE"],only_report["flow"]["modes"]["gaussian_prior"]["test"]["point_MSE"],places=5)

    def test_short_runner_uses_shared_environment_registry(self):
        import json
        import pandas as pd
        from tools.run_fpem_colab_short_probability import main as short_main
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); t=np.arange(1500)
            columns={"date":pd.date_range("2010-01-01",periods=len(t),freq="D")}
            for j in range(8):
                columns["OT" if j==7 else f"x{j}"]=np.sin(t/(5+j))+np.cos(t/31+j)
            pd.DataFrame(columns).to_csv(root/"exchange_rate.csv",index=False)
            out=root/"pilot"; registry=root/"registry"
            short_main(["--data-root",str(root),"--output-dir",str(out),"--registry",str(registry),
                "--gpu","-1","--env-num","2","--d-model","8","--d-ff","16","--n-heads","2",
                "--e-layers","1","--a0-epochs","1","--point-epochs","1","--router-epochs","1",
                "--eiil-steps","2","--point-stride","12","--flow-stride","12",
                "--head-lrs","0.0001","--lambda-values","0.01","--variation-lrs","0.0001",
                "--r3-entropy-lambdas","0.1","--flow-epochs","1","--flow-steps","1",
                "--flow-val-samples","2","--flow-test-samples","100","--flow-chunk-size","25"])
            q_info=json.loads((out/"teacher_q.json").read_text())
            artifact=Path(q_info["artifact_dir"])
            self.assertEqual(artifact.parent.name,"seed_2021")
            self.assertTrue((artifact/"router.pt").is_file())
            with np.load(artifact/"assignments_train.npz",allow_pickle=False) as saved:
                self.assertEqual(saved["q"].shape[1],2)
                protocol=json.loads((out/"protocol.json").read_text())
                self.assertLess(saved["sample_id"].max(),protocol["parts"]["point_fit"][1])
            self.assertTrue((out/"complete").is_file())
            report=json.loads((out/"metrics.json").read_text())
            self.assertEqual(report["f03_scope"],"full")
            self.assertTrue((out/"F03+R3+Flow"/"flow"/"gaussian_prior"/"gaussian_prior.pt").is_file())
            self.assertTrue((out/"F03+R3"/"metrics.json").is_file())


if __name__ == "__main__": unittest.main()
