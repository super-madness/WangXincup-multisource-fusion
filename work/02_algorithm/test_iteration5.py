"""Behavioral contracts for chain separation and observable state features."""
import unittest
import numpy as np
import pandas as pd
from b04_pipeline import Segment, describe_chains, link_local, segment_observations
from fusion_v5 import split_chains, assign_waveform_tracks, assign_coherent
from state_v5 import extended_features
from test_iteration4 import chain


class ChainSplitTests(unittest.TestCase):
    def setUp(self):
        n=400
        self.obs=pd.DataFrame({'platform_id':['p1']*n, 'time':np.arange(n)/1000,
                'toa':np.arange(n)*1000., 'doa':np.tile([359.9,.1],n//2),
                'sensor_lontitude':[120.]*n, 'sensor_latitude':[25.]*n,
                'param1':[9000.]*n,'param2':np.tile([2.,4.],n//2),'param3':[10.]*n})
        self.prob=np.tile([[.95,.05],[.05,.95]],(n//2,1))
        self.labels=np.array(['R01','R02'])
        self.chains=describe_chains(link_local(segment_observations(self.obs)),self.prob,self.labels,{},'p1a')

    def test_split_covers_each_pulse_once_and_respects_circular_bearing(self):
        result=split_chains(self.obs,self.prob,self.chains,{},self.labels,'p1a')
        self.assertEqual(len(result),2)
        np.testing.assert_array_equal(np.sort(np.concatenate([c['rows'] for c in result])),np.arange(400))
        for c in result:
            for segment in c['segments']:
                self.assertLess(min(segment.angle,360-segment.angle),1.)

    def test_uncertain_waveforms_do_not_force_a_split(self):
        weak=np.full_like(self.prob,.5)
        self.assertEqual(len(split_chains(self.obs,weak,self.chains,{},self.labels,'p1a')),len(self.chains))

    def test_waveform_disagreement_without_geometry_keeps_original_chain(self):
        obs=self.obs.copy(); obs['time']=np.arange(400)/100
        mixed=self.mixed_windows(obs)
        result=split_chains(obs,self.prob,mixed,{},self.labels,'p1a',minimum_separation=.25)
        self.assertEqual(len(result),1)

    def mixed_windows(self, obs):
        segments=[Segment(rows,float(np.median(obs.time.iloc[rows])),0.,120.,25.)
                  for rows in np.array_split(np.arange(len(obs)),8)]
        return describe_chains([('p1',9,segments)],self.prob,self.labels,{},'p1a')

    def test_persistent_distinct_bearings_allow_split_across_north(self):
        obs=self.obs.copy();obs['time']=np.arange(400)/100;obs['doa']=np.tile([359.5,.5],200)
        result=split_chains(obs,self.prob,self.mixed_windows(obs),{},self.labels,'p1a',minimum_separation=.25)
        self.assertEqual(len(result),2)
        np.testing.assert_array_equal(np.sort(np.concatenate([c['rows'] for c in result])),np.arange(400))

    def test_truth_columns_cannot_affect_split_or_features(self):
        poisoned=self.obs.assign(target_id='wrong',target_class='wrong',target_state='wrong')
        a=split_chains(self.obs,self.prob,self.chains,{},self.labels,'p1a')
        b=split_chains(poisoned,self.prob,self.chains,{},self.labels,'p1a')
        for x,y in zip(a,b,strict=True): np.testing.assert_array_equal(x['rows'],y['rows'])
        groups=np.repeat([0,1],200)
        predicted=self.labels[self.prob.argmax(axis=1)]
        np.testing.assert_allclose(extended_features(self.obs,groups,predicted,self.labels),
                                   extended_features(poisoned,groups,predicted,self.labels),equal_nan=True)

    def test_no_b_tracks_keeps_every_chain_unmatched(self):
        result=assign_waveform_tracks(self.chains)
        self.assertEqual(sum(len(c['rows']) for cs in result.values() for c in cs),400)
        self.assertTrue(all(k.startswith('unlinked_') for k in result))

    def test_incompatible_overlapping_chains_do_not_share_track(self):
        a=chain('a','p1',candidates=[('t1',.1)])
        b=chain('b','p1',candidates=[('t1',.2)])
        b['scores']=np.array([0.,1.]); b['label']='R02'
        groups=assign_waveform_tracks([a,b])
        self.assertLessEqual(len(groups.get('track_t1',[])),1)
        self.assertEqual(sum(len(v) for v in groups.values()),2)

    def test_coherent_tracks_share_one_predicted_class_across_platforms(self):
        a=chain('a','p1',candidates=[('t1',.1),('t2',.4)])
        b=chain('b','p2',candidates=[('t1',.1),('t2',.2)])
        b['scores']=np.array([0.,1.]);b['label']='R02'
        groups=assign_coherent([a,b])
        self.assertEqual(len([k for k in groups if k.startswith('track_')]),2)
        for k,members in groups.items():
            if k.startswith('track_'): self.assertEqual(len({m['label'] for m in members}),1)

    def test_coherent_assignment_preserves_unmatched_observations(self):
        a,b=chain('a','p1',candidates=[('t1',.1)]),chain('b','p2')
        groups=assign_coherent([a,b])
        self.assertEqual(sum(len(m) for m in groups.values()),2)
        self.assertTrue(any(k.startswith('unlinked_') for k in groups))


if __name__=='__main__': unittest.main()
