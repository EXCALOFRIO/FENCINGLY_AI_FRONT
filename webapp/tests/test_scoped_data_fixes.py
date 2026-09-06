"""Regression tests for the four explicitly authorized data fixes; synthetic data only."""
import ast
import copy
import datetime
import os
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from fencingly_v2 import clip_quality as Q, context as C, dataset_update as U
from fencingly_v2 import split_contract as S, store as ST, train as TR, dataset as D


def notebook_cell(name, index):
    # Los notebooks que inspecciona este test son los heredados de tests/fixtures/legacy_notebooks/, no los
    # de webapp/. Sin este defecto, ejecutar el fichero suelto (sin run_checks.py) daba 4 errores.
    legacy=Path(__file__).resolve().parent/'fixtures'/'legacy_notebooks'
    default=legacy if legacy.is_dir() else Path(__file__).resolve().parents[1]
    root=Path(os.environ.get('FENCINGLY_TEST_NOTEBOOK_ROOT',default))
    return ''.join(json.loads((root/name).read_text(encoding='utf-8'))['cells'][index]['source'])


def hashes(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}


def raw_records(weapon='foil', extra=False):
    rows=[dict(gfycat_gfy_id=f'{weapon}_{i}', tournament_id=f'tournament{i}2022', weapon=weapon,
               gender='female', fotl_name=f'A{i}', fotr_name=f'B{i}', left_score=1,right_score=0,
               touch='left',download_url='unused') for i in range(12 if extra else 3)]
    return rows


def vm(cuts=(7.,), onset=7.):
    return dict(duration_s=12., n_samples=120,n_cuts=len(cuts),cuts_t=list(cuts),replay_runs=[],freeze_runs=[],
                segments=[{}],n_other_cam_segs=0,n_zoomed_segs=0,main_seg=(0.,12.),main_blob_h=.4,
                split_screen=False,center_edge_frac=0.,pan_range_frac=0.,pan_jump_max=0.,motion_thr=.02,
                t_onset=onset,t_halte=10.1,action_truncated=False,sharpness=1.,mean_brightness=100.,motion=np.ones(120))


def index_row(**kw):
    r=dict(clip_id='synthetic',status='ok',tournament_id='t',weapon='foil',touch='left',label_ok=True,
           fps=30.,n_frames_clip=360,t_touch_s=10.,f0=180,f1=310,n_valid_lights=1,
           touch_lights={'red_L':300,'green_R':None},coverage_L=1.,coverage_R=1.,size=[1280,720])
    r.update(kw); return r


def video_sample():
    return dict(fps=30.,n=360,w=1280,h=720)


class QualityWindowFixTests(unittest.TestCase):
    def assess(self,row,measures=None):
        with mock.patch.object(Q,'video_measures',return_value=measures or vm()):
            return Q.assess_clip(None,row,sample=video_sample())

    def test_onset_three_seconds_before_touch_is_not_truncated_by_default(self):
        out=Q._window_fields(10.,7.,0.,12.,12.)
        self.assertEqual(out['truncated_s'],0.)
        self.assertEqual(out['dead_time_s'],1.)

    def test_cut_minus_three_seconds_is_inside_real_four_second_window(self):
        out=self.assess(index_row())
        self.assertTrue(out['cut_in_window'])
        self.assertEqual(out['qc_window_start_s'],6.)
        self.assertEqual(out['truncated_s'],0.)

    def test_allez_trims_only_planned_window_and_input_is_not_mutated(self):
        row=index_row(clock_running_s=[8.,10.1]); row.pop('f0'); row.pop('f1')
        before=copy.deepcopy(row)
        out=self.assess(row)
        self.assertAlmostEqual(out['qc_window_start_s'],8.5)
        self.assertFalse(out['cut_in_window'])
        self.assertFalse(out['qc_window_is_actual'])
        self.assertEqual(row,before)

    def test_actual_extraction_overrides_new_allez_policy(self):
        out=self.assess(index_row(clock_running_s=[8.,10.1]))
        self.assertEqual(out['qc_window_start_s'],6.)
        self.assertTrue(out['cut_in_window'])
        self.assertTrue(out['qc_window_is_actual'])

    def test_post_truncated_excludes_events_outside_last_decoded_frame(self):
        measure=vm(cuts=(10.2,),onset=7.)
        measure['replay_runs']=[dict(t0=10.2,t1=11.,src_t0=1.,speed=1.)]
        measure['freeze_runs']=[(10.2,10.7)]
        out=self.assess(index_row(f1=304,f1_requested=310),measure)
        self.assertAlmostEqual(out['qc_window_end_s'],10.1)
        self.assertTrue(out['qc_post_truncated'])
        for key in ('cut_in_window','replay_in_window','freeze_in_window','freeze_in_action'):
            self.assertFalse(out[key],key)
        self.assertLessEqual(out['win_rec_t1'],10.1)

    def test_one_missing_post_frame_is_explicitly_decode_truncated(self):
        out=self.assess(index_row(f1=309,f1_requested=310),vm(cuts=()))
        self.assertTrue(out['qc_post_truncated'])
        self.assertTrue(out['qc_decode_truncated'])
        self.assertAlmostEqual(out['qc_window_end_s'],308/30)

    def test_boundary_cut_at_f0_is_not_inside_and_last_frame_is_inside(self):
        self.assertFalse(self.assess(index_row(),vm(cuts=(6.,)))['cut_in_window'])
        self.assertTrue(self.assess(index_row(),vm(cuts=(10.3,)))['cut_in_window'])

    def test_pipeline_custom_window_is_used_without_assuming_four_seconds(self):
        row=index_row(pipeline_config={'pre_s':2.,'post_s':.1,'use_clock':False})
        row.pop('f0'); row.pop('f1')
        out=self.assess(row)
        self.assertAlmostEqual(out['qc_window_start_s'],8.)
        self.assertAlmostEqual(out['qc_window_end_s'],10.1)
        self.assertFalse(out['cut_in_window'])

    def test_invalid_actual_window_cannot_fall_back_to_a_planned_valid_one(self):
        for bad in ({'f1':100},{'fps':0.},{'f0':None},{'f1':180}):
            with self.subTest(bad=bad):
                out=self.assess(index_row(**bad))
                self.assertFalse(out['qc_window_valid'])
                self.assertFalse(out['valid'])
                self.assertIn('no_window',out['flags'])

    def test_quality_score_direct_path_uses_effective_window(self):
        with mock.patch.object(Q,'video_measures',return_value=vm()):
            score,flags=Q.quality_score(index_row(),sample=video_sample())
        self.assertEqual(score,0.)
        self.assertIn('cut_in_window',flags)

    def test_missing_clock_endpoints_do_not_discard_a_real_window(self):
        out=self.assess(index_row(clock_running_s=[None,None]),vm(cuts=()))
        self.assertTrue(out['qc_window_valid'])
        self.assertEqual(out['qc_window_start_s'],6.)

    def test_cached_extraction_is_evaluated_as_an_extraction(self):
        out=self.assess(index_row(status='cached'),vm(cuts=()))
        self.assertTrue(out['qc_window_valid'])
        self.assertNotIn('no_window',out['flags'])

    def test_npz_real_length_overrides_stale_index_f1(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'sample.npz'; meta=index_row(f1=310)
            np.savez_compressed(p,meta_json=json.dumps(meta),poses=np.zeros((124,2,17,3)),
                                boxes=np.tile([[.1,.1,.4,.9],[.6,.1,.9,.9]],(124,1,1)),dup=np.zeros(124,bool))
            old=p.read_bytes()
            with mock.patch.object(Q,'video_measures',return_value=vm(cuts=(10.2,))):
                out=Q.assess_clip(None,index_row(),sample=video_sample(),npz_path=p)
            self.assertAlmostEqual(out['qc_window_end_s'],10.1)
            self.assertTrue(out['qc_post_truncated'])
            self.assertFalse(out['cut_in_window'])
            self.assertEqual(p.read_bytes(),old)

    def test_stale_window_flags_are_recomputed_when_video_evidence_is_supplied(self):
        row=index_row(n_cuts=1,cut_in_window=False)
        with mock.patch.object(Q,'video_measures',return_value=vm()) as compute:
            score,flags=Q.quality_score(row,sample=video_sample())
        self.assertIn('cut_in_window',flags)
        self.assertEqual(score,0.)
        compute.assert_called_once()

    def test_legacy_false_window_flags_without_evidence_are_not_certified(self):
        score,flags=Q.quality_score(index_row(n_cuts=1,cut_in_window=False))
        self.assertEqual(score,0.)
        self.assertIn('no_window',flags)

    def test_recommended_end_does_not_round_beyond_last_available_frame(self):
        out=self.assess(index_row(f1=303),vm(cuts=()))
        self.assertLessEqual(out['win_rec_t1'],out['qc_window_end_s'])
        self.assertTrue(out['qc_post_truncated'])

    def test_invalid_npz_time_axis_is_not_replaced_by_valid_frame_metadata(self):
        out=Q.effective_window(index_row(),duration_s=12.,decoded_n_frames=3,time_s=[6.,7.,6.5])
        self.assertFalse(out['qc_window_valid'])

    def test_report_describes_effective_not_fixed_25_second_window(self):
        out=self.assess(index_row(),vm(cuts=()))
        text=Q.quality_report(pd.DataFrame([out]))
        self.assertNotIn('Ventana fija 2.5',text)
        self.assertIn('efectiva',text.lower())


class GlobalRegistryFixTests(unittest.TestCase):
    def frame(self,clip='a',tour='one',split='train',**kw):
        return pd.DataFrame([dict(clip_id=clip,tournament_id=tour,split=split,**kw)])

    def test_registry_remembers_duplicate_keys_across_separate_calls(self):
        for key in ('clip_id','bout_id','video_sha256','input_npz_sha256','duplicate_group_id'):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as td:
                path=Path(td)/'global.json'
                a=self.frame(); b=self.frame('b','two','val')
                a[key]='shared'; b[key]='shared'
                S.frozen_splits(a,path); before=path.read_bytes()
                with self.assertRaisesRegex(ValueError,'compart|Fuga|conflict'):
                    S.frozen_splits(b,path)
                self.assertEqual(path.read_bytes(),before)

    def test_growth_and_weapon_order_do_not_reassign_previous_tournaments(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'global.json'
            a=S.frozen_splits(self.frame(weapon='foil'),path)
            b=S.frozen_splits(self.frame('b','one','val',weapon='epee'),path)
            self.assertEqual(a.iloc[0]['split'],b.iloc[0]['split'])
            self.assertGreater(b.attrs['split_registry']['overridden_input_splits'],0)
            S.frozen_splits(self.frame('c','three','test'),path)
            again=S.frozen_splits(self.frame(weapon='sabre'),path)
            self.assertEqual(again.iloc[0]['split'],'train')

    def test_optional_blank_duplicate_keys_are_not_false_overlap(self):
        df=pd.concat([self.frame(bout_id=''),self.frame('b','two','val',bout_id='')],ignore_index=True)
        self.assertEqual(S.validate_splits(df,require=())['shared_bouts'],0)

    def test_missing_clip_identifier_and_invalid_registry_rejected(self):
        with self.assertRaises(ValueError): S.validate_splits(self.frame(clip='  '),require=())
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'global.json'; p.write_text('{"version":1,"seed":7,"unit":"tournament"}',encoding='utf-8')
            before=p.read_bytes()
            with self.assertRaises(ValueError): S.frozen_splits(self.frame(),p)
            self.assertEqual(p.read_bytes(),before)

    def test_busy_registry_is_not_overwritten_or_unlocked(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'global.json'; S.frozen_splits(self.frame(),p)
            lock=p.with_name(p.name+'.lock'); lock.write_text('another-writer',encoding='utf-8')
            before=p.read_bytes()
            with self.assertRaises(ValueError): S.frozen_splits(self.frame('b','two','val'),p)
            self.assertEqual(p.read_bytes(),before)
            self.assertEqual(lock.read_text(encoding='utf-8'),'another-writer')

    def test_uncommitted_registry_proposal_does_not_create_files(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'not-created/global.json'
            out=S.frozen_splits(self.frame(),p,write=False)
            self.assertFalse(out.attrs['split_registry']['committed'])
            self.assertFalse(p.parent.exists())

    def test_legacy_assignments_are_preserved_and_history_is_not_certified(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'global.json'
            p.write_text(json.dumps(dict(version=1,seed=7,unit='tournament',assignments={'one':'test'})),encoding='utf-8')
            a=S.frozen_splits(self.frame(),p)
            state=S.registry_snapshot(p)['state']
            self.assertEqual(a.iloc[0]['split'],'test')
            self.assertEqual(state['version'],2)
            self.assertTrue(state['legacy_history_incomplete'])
            self.assertEqual(a.attrs['split_registry']['independence'],'not_established')


class UpdateRegistryFixTests(unittest.TestCase):
    def test_registry_argument_required_before_plan_or_restore_side_effects(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with mock.patch.object(U,'refresh_json',side_effect=AssertionError('network must not be reached')):
                with self.assertRaisesRegex(ValueError,'registro|registry'):
                    U.plan_update(root/'plan',new_clips=raw_records(),verbose=False)
            with mock.patch.object(U.cu.Checkpointer,'restore',side_effect=AssertionError('restore must not run')):
                with self.assertRaisesRegex(ValueError,'registro|registry'):
                    U.restore_and_update(root/'none.zip',root/'restore',verbose=False)
            self.assertFalse((root/'plan').exists())
            self.assertFalse((root/'restore').exists())

    def test_growth_and_two_weapon_workdirs_share_one_registry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); registry=root/'global.json'
            for wp in ('foil','epee'):
                U.plan_update(root/wp,weapon=wp,new_clips=raw_records(wp),split_registry=registry,verbose=False)
            a=pd.read_csv(root/'foil/manifest_foil.csv').set_index('tournament_id')['split']
            b=pd.read_csv(root/'epee/manifest_epee.csv').set_index('tournament_id')['split']
            self.assertEqual(a.to_dict(),b.to_dict())
            U.plan_update(root/'foil',new_clips=raw_records(extra=True)[::-1],split_registry=registry,verbose=False)
            again=pd.read_csv(root/'foil/manifest_foil.csv').set_index('tournament_id')['split']
            self.assertEqual(a.to_dict(),again.loc[a.index].to_dict())

    def test_plan_preserves_old_assignments_when_registering_history(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); work=root/'foil'; work.mkdir()
            previous=U._as_manifest(raw_records(),'foil'); previous['split']='train'
            previous.to_csv(work/'manifest_foil.csv',index=False)
            U.plan_update(work,new_clips=raw_records(extra=True),split_registry=root/'global.json',verbose=False)
            new=pd.read_csv(work/'manifest_foil.csv').set_index('clip_id')
            self.assertTrue(new.loc[previous.clip_id,'split'].eq('train').all())

    def test_duplicate_history_rejection_does_not_write_new_manifest_or_registry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); registry=root/'global.json'; rows=raw_records()
            first=U._as_manifest(rows,'foil'); first['split']='train'; first['video_sha256']='shared'
            U.plan_update(root/'foil',new_clips=first,split_registry=registry,verbose=False)
            before=registry.read_bytes()
            other=U._as_manifest(raw_records('epee'),'epee'); other['tournament_id']+='new'; other['split']='test'; other['video_sha256']='shared'
            with self.assertRaises(ValueError):
                U.plan_update(root/'epee',weapon='epee',new_clips=other,split_registry=registry,verbose=False)
            self.assertEqual(registry.read_bytes(),before)
            self.assertFalse((root/'epee/manifest_epee.csv').exists())

    def test_save_false_is_a_readonly_proposal_not_a_hidden_commit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); registry=root/'global.json'; work=root/'foil'
            U.plan_update(work,new_clips=raw_records(),split_registry=registry,verbose=False)
            before=hashes(root)
            plan=U.plan_update(work,new_clips=raw_records(extra=True),split_registry=registry,save=False,verbose=False)
            self.assertEqual(hashes(root),before)
            self.assertFalse(plan.attrs['split_registry']['committed'])

    def test_merge_uses_registry_and_manifest_not_stale_process_split(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); registry=root/'global.json'; work=root/'foil'
            man=U._as_manifest(raw_records(),'foil'); man['split']='train'
            U.plan_update(work,new_clips=man,split_registry=registry,verbose=False)
            base=pd.DataFrame([dict(clip_id=man.iloc[0].clip_id,status='ok',tournament_id=man.iloc[0].tournament_id,split='test',y=1)])
            checkpoint=mock.Mock(); checkpoint.index.return_value=base; checkpoint.rebuild_index.return_value=0
            (work/'npz').mkdir(exist_ok=True)
            with mock.patch.object(U.cu,'Checkpointer',return_value=checkpoint):
                out=U.merge_after_processing(work,split_registry=registry,verbose=False)
            self.assertEqual(out.iloc[0]['split'],'train')
            self.assertEqual(out.iloc[0]['y'],0)
            self.assertNotIn('split_man',out)

    def test_global_validation_happens_before_weapon_filter(self):
        with tempfile.TemporaryDirectory() as td:
            rows=U._as_manifest(raw_records('foil')+raw_records('epee'),None)
            rows['split']=np.where(rows.weapon.eq('foil'),'train','test')
            rows.loc[rows.weapon.eq('epee'),'tournament_id']+='other'
            rows['video_sha256']='same_video'
            with self.assertRaises(ValueError):
                U.prepare_manifest(rows,'foil',split_registry=Path(td)/'global.json')

    def test_merge_without_registry_fails_before_checkpoint_effects(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(U.cu,'Checkpointer') as checkpoint:
            with self.assertRaisesRegex(ValueError,'registro|registry'):
                U.merge_after_processing(Path(td)/'missing')
            checkpoint.assert_not_called()

    def test_restore_requires_registry_outside_restore_tree_and_forwards_it(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); work=root/'work'; registry=root/'global.json'
            with mock.patch.object(U.cu,'Checkpointer') as checkpoint:
                with self.assertRaises(ValueError):
                    U.restore_and_update(root/'p.zip',work,split_registry=work/'reg.json')
                checkpoint.assert_not_called()
            plan=pd.DataFrame(); plan.attrs.update(diff={},report_md='fixture',new_version={})
            with mock.patch.object(U.cu,'Checkpointer'), mock.patch.object(U,'_rescue_zip_members',return_value={'json_zip_date':None}), \
                 mock.patch.object(U,'data_version',return_value={}), mock.patch.object(U,'plan_update',return_value=plan) as updater:
                U.restore_and_update(root/'p.zip',work,split_registry=registry,verbose=False)
            self.assertEqual(updater.call_args.kwargs['split_registry'],registry)

    def test_notebook1_wires_global_registry_and_does_not_swallow_split_errors_as_ocr(self):
        source=notebook_cell('FENCINGLY_1_datos.ipynb',6)
        self.assertNotIn('M.build_manifest',source)
        self.assertIn('split_registry=SPLIT_REGISTRY',source)
        self.assertLess(source.index('DU.restore_and_update'),source.index('DU.prepare_manifest'))
        code=ast.parse(notebook_cell('FENCINGLY_1_datos.ipynb',16))
        for node in ast.walk(code):
            if isinstance(node,ast.Try):
                self.assertFalse(any(isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='merge_after_processing'
                                     for stmt in node.body for call in ast.walk(stmt)))

    def test_comparison_without_registry_does_not_invent_splits(self):
        diff=U.compare_with_latest(None,raw_records())
        self.assertNotIn('split',diff['new_manifest'])
        self.assertEqual(diff['split_status'],'unassigned_comparison_only')


class ExternalStoreSelectionFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        npz=self.root/'npz'; npz.mkdir(); rows=[]
        for i,split in enumerate(('train','val','test')):
            n=16; cid=f'synthetic{i}'; p=np.zeros((n,2,17,3),np.float32); p[...,2]=.9
            p[:,0,:,0]=.3; p[:,1,:,0]=.7; p[...,1]=.5; p[:,:,[5,6],1]=.3
            p[:,:,[7,8,9,10],1]=.35; p[:,:,[13,14],1]=.7; p[:,:,[15,16],1]=.9
            lights=np.zeros((n,4),np.uint8); lights[10:,:2]=1
            meta=dict(clip_id=cid,fps=30.,size=[1280,720],f0=0,f1=n,t_touch_s=10/30,
                      temporal_version='sample_time_v1',pipeline_version='2026-09-05.time1')
            boxes=np.tile(np.array([[.1,.1,.45,.95],[.55,.1,.9,.95]],np.float32),(n,1,1))
            np.savez_compressed(npz/f'{cid}.npz',poses=p,boxes=boxes,lights=lights,source=np.zeros((n,2),np.uint8),
                                pan=np.zeros(n,np.float32),dup=np.zeros(n,bool),
                                time_s=np.arange(n)/30,light_observed=np.ones((n,4),bool),meta_json=json.dumps(meta))
            rows.append(dict(clip_id=cid,tournament_id=f't{i}',bout_id=f'b{i}',status='ok',y=i%2,split=split,
                             label_ok=True,coverage_L=1.,coverage_R=1.,n_valid_lights=2,touch='right' if i%2 else 'left'))
        self.index=pd.DataFrame(rows); self.index.to_csv(self.root/'index.csv',index=False)
        self.store_dir=self.root/'store'; ST.build_store(self.root/'index.csv',npz,self.store_dir,progress=False)
        self.store=ST.Store(self.store_dir)
        self.registry=self.root/'global.json'
        reassigned=self.store.meta.copy(); reassigned['split']=['val','train','test']
        S.frozen_splits(reassigned,self.registry)

    def tearDown(self):
        self.store.close(); self.tmp.cleanup()

    def test_selection_changes_rows_not_store_bytes_and_reload_is_valid(self):
        before=hashes(self.store_dir); original=self.store.meta.copy(deep=True)
        path=self.root/'selection.json'
        selection=ST.build_split_selection(self.store,self.registry,out_path=path)
        view=self.store.with_splits(path)
        self.assertEqual(view.meta['split'].tolist(),['val','train','test'])
        self.assertEqual(selection['selection_schema_version'],1)
        self.assertEqual(self.store.info['store_schema_version'],5)
        train_s,val_s=TR.from_store(view,'train'),TR.from_store(view,'val')
        self.assertEqual(train_s[0]['row']['clip_id'],'synthetic1')
        self.assertEqual(train_s[0]['row']['split'],'train')
        diag=TR._training_split_diagnostics(train_s,val_s)
        self.assertEqual(diag['shared_known_ids']['clip_id'],0)
        self.assertEqual(TR._sample_rows(train_s)[0]['split'],'train')
        self.assertIn('split_selection_sha256',train_s.selection)
        self.assertEqual(train_s[0]['selection']['split_selection_sha256'],view.selection_provenance['split_selection_sha256'])
        D.to_feature_data(train_s[0])
        pd.testing.assert_frame_equal(self.store.meta,original)
        self.assertEqual(hashes(self.store_dir),before)
        self.store.close(); self.store=ST.Store(self.store_dir)
        self.assertEqual(self.store.with_splits(path).meta['split'].tolist(),['val','train','test'])
        self.assertEqual(hashes(self.store_dir),before)

    def test_subset_reorder_and_independent_metadata_copies(self):
        selection=ST.build_split_selection(self.store,self.registry,clip_ids=['synthetic2','synthetic0'])
        view=self.store.with_splits(selection)
        self.assertEqual(view.sample(0)['row']['clip_id'],'synthetic2')
        copy_meta=view.meta; copy_meta.loc[0,'split']='train'
        self.assertEqual(view.meta.iloc[0]['split'],'test')
        selection['rows'][0]['split']='train'
        self.assertEqual(view.sample(0)['row']['split'],'test')
        with self.assertRaises(ValueError): TR.from_store(view,'train')

    def test_unknown_duplicate_ids_wrong_store_and_tampered_split_rejected(self):
        for ids in (['missing'],['synthetic0','synthetic0']):
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                ST.build_split_selection(self.store,self.registry,clip_ids=ids)
        selection=ST.build_split_selection(self.store,self.registry)
        bad=copy.deepcopy(selection); bad['rows'][0]['split']='train'
        with self.assertRaises(ValueError): self.store.with_splits(bad)
        bad=copy.deepcopy(selection); bad['store_binding']['meta_sha256']='0'*64
        with self.assertRaises(ValueError): self.store.with_splits(bad)

    def test_selection_is_external_and_exclusively_created(self):
        with self.assertRaises(ValueError):
            ST.build_split_selection(self.store,self.registry,out_path=self.store_dir/'selection.json')
        p=self.root/'s.json'; ST.build_split_selection(self.store,self.registry,out_path=p); before=p.read_bytes()
        with self.assertRaises(FileExistsError): ST.build_split_selection(self.store,self.registry,out_path=p)
        self.assertEqual(p.read_bytes(),before)

    def test_missing_registry_is_not_created_by_store_selection(self):
        p=self.root/'missing_registry.json'
        with self.assertRaises(ValueError): ST.build_split_selection(self.store,p)
        self.assertFalse(p.exists())

    def test_recomputed_checksum_cannot_replace_targets_or_store_binding(self):
        selection=ST.build_split_selection(self.store,self.registry)
        for change in ('target','binding'):
            bad=copy.deepcopy(selection)
            if change=='target': bad['rows'][0]['y']=1
            else: bad['store_binding']['meta_sha256']='0'*64
            bad.pop('selection_sha256'); bad['selection_sha256']=S._state_hash(bad)
            with self.subTest(change=change),self.assertRaises(ValueError): self.store.with_splits(bad)

    def notebook_namespace(self):
        return {'os':os,'datetime':datetime,'pd':pd,'np':np,'ST':ST,'TR':TR,'store':self.store,
                'WORK_DIR':str(self.root),'STORE_DIR':str(self.store_dir),'cfg1':{},'display':lambda *_:None}

    def test_notebook2_selects_from_global_registry_without_mutating_store(self):
        local=self.root/'tournament_splits.json'
        local.write_text(json.dumps(dict(version=1,seed=7,unit='tournament',assignments={'t0':'val','t1':'train','t2':'test'})),encoding='utf-8')
        before=hashes(self.store_dir); namespace=self.notebook_namespace()
        with mock.patch.dict(os.environ,{'FENCINGLY_SPLIT_REGISTRY':str(self.registry),'FENCINGLY_SPLIT_SELECTION':''}):
            exec(compile(notebook_cell('FENCINGLY_2_entrenamiento.ipynb',6),'Notebook2:cell6','exec'),namespace)
        self.assertEqual(hashes(self.store_dir),before)
        self.assertEqual(namespace['train_s'][0]['row']['clip_id'],'synthetic1')
        norm=TR.fit_normalizer(namespace['train_s'])
        X,mask,y,_=TR.SeqData(namespace['train_s'],T_max=self.store.T_max,normalizer=norm)[0]
        self.assertGreater(int(mask.sum()),0)
        self.assertEqual(int(y),1)
        self.assertEqual(hashes(self.store_dir),before)

    def test_notebook2_requires_explicit_registry_or_verified_snapshot(self):
        before=hashes(self.store_dir)
        with mock.patch.dict(os.environ,{'FENCINGLY_SPLIT_REGISTRY':'','FENCINGLY_SPLIT_SELECTION':''}):
            with self.assertRaisesRegex(ValueError,'registro|snapshot|split'):
                exec(compile(notebook_cell('FENCINGLY_2_entrenamiento.ipynb',6),'Notebook2:cell6','exec'),self.notebook_namespace())
        self.assertEqual(hashes(self.store_dir),before)

    def test_notebook2_can_use_part1_snapshot_without_extending_registry(self):
        state=S.registry_snapshot(self.registry); p=self.root/'snapshot.json'
        p.write_text(json.dumps(state['state']),encoding='utf-8')
        namespace=self.notebook_namespace()
        namespace['cfg1']={'split_registry_snapshot':p.name,'split_registry_sha256':state['state_sha256']}
        before=p.read_bytes()
        with mock.patch.dict(os.environ,{'FENCINGLY_SPLIT_REGISTRY':'','FENCINGLY_SPLIT_SELECTION':''}):
            exec(compile(notebook_cell('FENCINGLY_2_entrenamiento.ipynb',6),'Notebook2:cell6','exec'),namespace)
        self.assertEqual(p.read_bytes(),before)
        self.assertEqual(namespace['train_s'][0]['row']['split'],'train')
        self.assertIn('split_selection_sha256',namespace['train_s'].selection)

    def test_registry_growth_does_not_invalidate_an_existing_selection_snapshot(self):
        p=self.root/'s.json'; ST.build_split_selection(self.store,self.registry,out_path=p)
        before=p.read_bytes()
        S.frozen_splits(pd.DataFrame([dict(clip_id='extra',tournament_id='extra',split='train')]),self.registry)
        self.assertEqual(self.store.with_splits(p).sample(0)['row']['split'],'val')
        self.assertEqual(p.read_bytes(),before)


class PackedContextFixTests(unittest.TestCase):
    def test_packed_payload_derives_audio_width(self):
        for channels in (0,4,7,8):
            with self.subTest(channels=channels),mock.patch.object(C,'N_AUDIO',channels):
                d=C.memory_cost(T=1,n_clips=1)
                self.assertEqual(d['context_packed_per_clip_B'],6+channels*2)
        self.assertEqual(C.memory_cost(T=1,n_clips=1)['context_packed_per_clip_B'],20)

    def test_context_and_bits_unchanged_by_estimate_fix(self):
        lights=np.array([[0,1,0,1],[1,0,1,0]],np.float32)
        np.testing.assert_array_equal(C.unpack_light_bits(C.pack_light_bits(lights)),lights)
        features,names,_=C.encode_context(lights,None,30.,t_touch=1)
        self.assertEqual(features.shape,(2,17)); self.assertEqual(len(names),17)


if __name__=='__main__': unittest.main()
