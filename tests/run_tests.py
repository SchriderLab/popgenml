# -*- coding: utf-8 -*-
import argparse
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import ks_2samp

from popgenml import pgml
from popgenml.data import PGTreeSequence, relate, singer
from popgenml.data.datasets import HDF5ChunkDataset, HDF5ChunkLoader, LiveSimulationDataset
from popgenml.data.distances import cost_hamming, cost_iou, tree_emd, tree_kl
from popgenml.data.distributions import TruncatedExponential, UniformFloatDiscrete
from popgenml.data.functions import (
    distmat_to_tree,
    graph_to_tree,
    newick_to_tree,
    tree_to_FW,
    tree_to_distmat,
    tree_to_graph,
)
from popgenml.data.histories import (
    ChebyshevHistory,
    ChebyshevSFSHistory,
    ExponentialHistory,
    ExponentialSFSHistory,
    PiecewiseConstantHistory,
)
from popgenml.data.io_ import append_to_ms, load_ms, load_vcf, write_to_ms, write_vcf
from popgenml.data.simulators import DiscoalSimulator, MSPrimeSimulator, SLiMSimulator
from popgenml.data.stats import (
    het_diversity,
    ld_stats,
    sfs,
    tajimas_d,
    theta_pi,
    watterson_theta,
)
from popgenml.data.transforms import (
    Compose,
    FastSeriate,
    Flip,
    PadCrop,
    RandomSampleShuffle,
    SiteDistanceMatrixTransform,
    WindowedStats,
)
from popgenml.data.trees import extract_standardized_trees
from popgenml.models.gcn_layers import GATSeqClassifier
from popgenml.models.layers import MLP, RNNEstimator
from popgenml.models.torchvision import resnet18
from popgenml.models.unet import NestedUNet, UNet


CONSTANT_CONFIG = """[base]
mu = 1.5e-8
r = 1.007e-8
L = 100000
ploidy = 2

[samples]
pop1 = {'N0': 10000, 'n': 4}
"""


def test_statistical_equivalency(sim_class1, sim_class2, sample_config, n_iters=50):
    """General helper to compare two simulator classes."""
    S1 = []
    S2 = []

    D1 = []
    D2 = []

    sim1 = sim_class1(sample_config)
    sim2 = sim_class2(sample_config)

    for i in range(1, n_iters + 1):
        sim1.set_seeds({'Nt': i})
        sim2.set_seeds({'Nt': i})

        s1 = sim1.simulate(seeds=(i, i))
        s2 = sim2.simulate(seeds=(i, i))

        ts = s1['ts'].simplify(reduce_to_site_topology=True)
        tree1 = ts.first()

        ts2 = s2['ts']
        try:
            ts2 = ts2.simplify(reduce_to_site_topology=True)
            tree2 = ts2.first()
        except Exception:
            tree2 = ts2[0]

        D2.extend(tree_to_distmat(tree2))
        D1.extend(tree_to_distmat(tree1))

        S1.append(sim1.simulate(seeds=(i, i))['x'].shape[1])
        S2.append(sim2.simulate(seeds=(i, i))['x'].shape[1])

    _, p_value = ks_2samp(S1, S2)
    assert p_value > 0.01, (
        f"{sim_class1.__name__} and {sim_class2.__name__} produced divergent site frequencies... (p={p_value})"
    )

    _, p_value = ks_2samp(D1, D2)
    assert p_value > 0.01, (
        f"{sim_class1.__name__} and {sim_class2.__name__} produced divergent pairwise TMRCAs... (p={p_value})"
    )


def run_simulator_tests():
    print('Running [Simulator Tests]...')

    constant_config = """[base]
mu = 1.5e-8
r = 1.007e-8
L = 100000
ploidy = 2

[samples]
pop1 = {'N0': 10000, 'n': 2}
"""

    cheby_config = """[base]
mu = 1.5e-8
r = 1.007e-8
L = 100000
ploidy = 2

[samples]
pop1 = {'Nt': 'ChebyshevHistory(target_snps=250, n_haps=4, volatility = 1.0, N_min = 10, N_max = 1e4)', 'n': 2}
"""

    print('  testing [msprime seed determinism]...')
    sim = MSPrimeSimulator(constant_config)
    r1 = sim.simulate(seeds=(42, 42))
    r2 = sim.simulate(seeds=(42, 42))
    assert np.array_equal(r1['x'], r2['x']), "MSPrimeSimulator haplotypes not deterministic under fixed seeds"
    assert np.array_equal(r1['pos'], r2['pos']), "MSPrimeSimulator positions not deterministic under fixed seeds"
    print('  success!')

    print('  testing [msprime multi-population migration smoke test]...')
    mig_config = """[base]
mu = 1.5e-8
r = 1.0e-8
L = 50000
ploidy = 2

[samples]
pop1 = {'N0': 5000, 'n': 2}
pop2 = {'N0': 5000, 'n': 2}

[ancestral]
anc = {'N0': 5000}

[splits]
split1 = {'T': 2000, 'derived': ['pop1', 'pop2'], 'ancestral': 'anc'}

[migrations]
mig1 = {'source': 'pop1', 'dest': 'pop2', 'rate': 1e-4}
"""
    mig_sim = MSPrimeSimulator(mig_config)
    mig_ret = mig_sim.simulate(seeds=(7, 7))
    assert mig_ret['x'].shape[0] == 8, f"Expected 8 haplotypes, got {mig_ret['x'].shape[0]}"
    assert mig_ret['x'].shape[1] == len(mig_ret['pos'])
    print('  success!')

    print('  testing [discoal <=> msprime (constant pop)]...')
    test_statistical_equivalency(MSPrimeSimulator, DiscoalSimulator, constant_config)
    print('  success!')

    print('  testing [discoal <=> msprime (cheby)]...')
    test_statistical_equivalency(MSPrimeSimulator, DiscoalSimulator, cheby_config)
    print('  success!')

    # Lowering iterations for SLiM tests as forward simulations are much slower
    print('  testing [slim <=> msprime (constant pop)]...')
    test_statistical_equivalency(MSPrimeSimulator, SLiMSimulator, constant_config, n_iters=20)
    print('  success!')

    print('  testing [slim <=> msprime (cheby)]...')
    test_statistical_equivalency(MSPrimeSimulator, SLiMSimulator, cheby_config, n_iters=20)
    print('  success!')

    print('[Simulator Tests] PASSED!')


def run_conversion_test():
    print('Running [Tree Conversion Tests]...')

    sim = MSPrimeSimulator(CONSTANT_CONFIG)
    ret = sim.simulate(seeds=(123, 123))
    ts = ret['ts'].simplify(reduce_to_site_topology=True)
    tree = ts.first()
    n = ts.num_samples

    # 1. tree_to_distmat <-> distmat_to_tree round-trip
    D = tree_to_distmat(tree)
    assert D.shape == (n * (n - 1) // 2,), f"Unexpected condensed distmat shape: {D.shape}"
    tree_from_D, _ = distmat_to_tree(D)
    D_rt = tree_to_distmat(tree_from_D)
    assert np.allclose(D, D_rt, rtol=1e-4, atol=1e-4), "distmat round-trip TMRCAs diverged"
    assert tree.rf_distance(tree_from_D) == 0, "distmat round-trip changed tree topology"

    # 2. tree_to_graph <-> graph_to_tree round-trip
    X, edges = tree_to_graph(tree, n=n)
    assert X.shape == (2 * n - 1, 2), f"Unexpected graph feature shape: {X.shape}"
    assert edges.shape == (2 * n - 2, 2), f"Unexpected edge_index shape: {edges.shape}"
    tree_from_G = graph_to_tree(X, edges)
    assert tree.rf_distance(tree_from_G) == 0, "graph round-trip changed tree topology"
    D_g = tree_to_distmat(tree_from_G)
    assert np.allclose(D, D_g, rtol=1e-4, atol=1e-2), "graph round-trip TMRCAs diverged"

    # 3. tree_to_FW
    F, W, s = tree_to_FW(tree)
    expected_tril = (n - 1) * n // 2
    assert F.shape == (expected_tril,), f"Unexpected F shape: {F.shape}"
    assert W.shape == (expected_tril,), f"Unexpected W shape: {W.shape}"
    assert len(s) == n and s[-1] == 0.0 and np.all(np.diff(s) <= 0), "Coalescence times s not sorted descending"

    # 4. newick_to_tree
    nwk = "((0:1.0,1:1.0):2.0,(2:1.5,3:1.5):1.5);"
    t_nwk = newick_to_tree(nwk)
    assert t_nwk.num_samples() == 4
    D_nwk = tree_to_distmat(t_nwk)
    assert np.isclose(D_nwk[0], 2.0, atol=1e-5), f"Expected pair (0,1) dist 2.0, got {D_nwk[0]}"
    assert np.isclose(D_nwk[-1], 3.0, atol=1e-5), f"Expected pair (2,3) dist 3.0, got {D_nwk[-1]}"

    # 5. extract_standardized_trees (full and downsampled)
    trees_std, snps_std = extract_standardized_trees(ts)
    assert len(trees_std) == ts.num_trees and len(snps_std) == ts.num_trees
    for t in trees_std:
        samples = sorted(t.samples())
        assert samples == list(range(n)), "Standardized leaf IDs must be 0..n-1"
        internal_times = [t.time(u) for u in range(n, 2 * n - 1)]
        assert np.all(np.diff(internal_times) >= 0), "Internal nodes not sorted by time"

    trees_sub, _ = extract_standardized_trees(ts, samples_to_keep=[0, 1, 2, 3])
    assert sorted(trees_sub[0].samples()) == [0, 1, 2, 3]

    print('[Tree Conversion Tests] PASSED!')


def run_pgml_test():
    print('Running [Rust pgml CWT Extension Tests]...')

    rng = np.random.default_rng(0)
    n_haps, n_sites = 8, 64
    x = rng.integers(0, 2, size=(n_haps, n_sites)).astype(np.float32)
    scales = [1.0, 2.0, 4.0, 8.0]

    configs = {
        'shannon': pgml.WaveletConfig.shannon(),
        'gaussian': pgml.WaveletConfig.gaussian(order=2),
        'morlet': pgml.WaveletConfig.morlet(w0=6.0),
        'haar': pgml.WaveletConfig.haar(),
        'smc': pgml.WaveletConfig.smc(),
    }

    for name, cfg in configs.items():
        out1 = pgml.compute_cwt(x, scales, cfg)
        out2 = pgml.compute_cwt(x, scales, cfg)
        assert out1.shape == (len(scales), n_haps, n_sites), f"{name}: unexpected shape {out1.shape}"
        assert np.all(np.isfinite(out1)), f"{name}: non-finite values in CWT output"
        assert np.allclose(out1, out2, atol=0.0), f"{name}: CWT output not deterministic"

        zeros_out = pgml.compute_cwt(np.zeros_like(x), scales, cfg)
        assert np.allclose(zeros_out, 0.0, atol=1e-6), f"{name}: zero input did not produce zero output"

    # Custom pad_len check
    out_padded = pgml.compute_cwt(x, scales, configs['shannon'], pad_len=32)
    assert out_padded.shape == (len(scales), n_haps, n_sites)
    assert np.all(np.isfinite(out_padded))

    print('[Rust pgml CWT Extension Tests] PASSED!')


def run_trees_and_distances_test():
    print('Running [PGTreeSequence & Tree Distance Tests]...')

    sim = MSPrimeSimulator(CONSTANT_CONFIG)
    ret1 = sim.simulate(seeds=(11, 11))
    ret2 = sim.simulate(seeds=(22, 22))

    ts1 = PGTreeSequence.from_tskit(ret1['ts'])
    ts1_pos = PGTreeSequence.from_tskit(ret1['ts'], positions=ret1['pos'] * sim.L)
    ts2 = PGTreeSequence.from_tskit(ret2['ts'])

    assert ts1.num_trees == ret1['ts'].num_trees
    assert ts1.total_snps == ret1['ts'].num_sites
    assert ts1_pos.total_snps == len(ret1['pos'])

    # Self-distance == 0 invariants
    assert ts1.rf_distance(ts1) == 0.0
    assert np.isclose(ts1.kc_distance(ts1), 0.0, atol=1e-6)
    assert np.isclose(ts1.rms_log_coal_error(ts1), 0.0, atol=1e-6)
    assert np.isclose(ts1.breakpoint_chamfer_distance(ts1), 0.0, atol=1e-6)
    assert np.isclose(ts1.symmetric_kl_divergence(ts1), 0.0, atol=1e-6)

    # Symmetry & non-negativity across distinct tree sequences (equal total SNPs via truncation)
    min_snps = min(ts1.total_snps, ts2.total_snps)
    if min_snps > 0:
        t1 = ret1['ts'].first()
        t2 = ret2['ts'].first()
        pg1 = PGTreeSequence(trees=[t1], snps=[min_snps])
        pg2 = PGTreeSequence(trees=[t2], snps=[min_snps])
        assert np.isclose(pg1.rf_distance(pg2), pg2.rf_distance(pg1), atol=1e-6)
        assert np.isclose(pg1.kc_distance(pg2), pg2.kc_distance(pg1), atol=1e-6)
        assert np.isclose(pg1.rms_log_coal_error(pg2), pg2.rms_log_coal_error(pg1), atol=1e-6)
        assert np.isclose(pg1.symmetric_kl_divergence(pg2), pg2.symmetric_kl_divergence(pg1), atol=1e-6)
        assert pg1.rf_distance(pg2) >= 0.0
        assert pg1.kc_distance(pg2) >= 0.0

    # from_tree_list construction
    std_trees, _ = extract_standardized_trees(ret1['ts'])
    single_trees = [t.tree_sequence for t in std_trees[:2]]
    intervals = np.array([[0.0, 50000.0], [50000.0, 100000.0]])
    positions = np.array([1000.0, 20000.0, 75000.0])
    pg_list = PGTreeSequence.from_tree_list(single_trees, intervals, positions=positions)
    assert pg_list.num_trees == 2
    assert pg_list.snps == [2, 1]

    # Single-tree EMD & KL distances
    t1 = ret1['ts'].first()
    t2 = ret2['ts'].first()
    assert np.isclose(tree_emd(t1, t1, metric='hamming'), 0.0, atol=1e-6)
    assert np.isclose(tree_emd(t1, t1, metric='iou'), 0.0, atol=1e-6)
    assert np.isclose(tree_kl(t1, t1), 0.0, atol=1e-6)
    assert tree_emd(t1, t2, metric='hamming') >= 0.0
    assert tree_emd(t1, t2, metric='iou') >= 0.0
    assert tree_kl(t1, t2) >= 0.0

    # Ground cost sanity
    assert cost_hamming(frozenset({0, 1}), frozenset({1, 2})) == 2
    assert np.isclose(cost_iou(frozenset({0, 1}), frozenset({1, 2})), 2.0 / 3.0)

    print('[PGTreeSequence & Tree Distance Tests] PASSED!')


def run_histories_and_distributions_test():
    print('Running [Distributions & Demographic Histories Tests]...')

    # 1. UniformFloatDiscrete
    vals = [0.1, 0.5, 2.5, 10.0]
    ufd = UniformFloatDiscrete(vals)
    assert np.isclose(np.sum(ufd.pmf(vals)), 1.0)
    assert ufd.pmf(999.0) == 0.0
    assert np.isclose(ufd.cdf(0.0), 0.0)
    assert np.isclose(ufd.cdf(10.0), 1.0)
    assert np.isclose(ufd.mean(), np.mean(vals))
    assert np.isclose(ufd.var(), np.var(vals))
    samples = ufd.rvs(size=200, random_state=42)
    assert np.all(np.isin(samples, vals))

    # 2. TruncatedExponential
    te = TruncatedExponential(a=1.0, b=5.0, lam=0.5)
    assert np.isclose(te.cdf(1.0), 0.0, atol=1e-7)
    assert np.isclose(te.cdf(5.0), 1.0, atol=1e-7)
    te_samples = te.rvs(size=500, random_state=42)
    assert np.all((te_samples >= 1.0) & (te_samples <= 5.0))

    # 3. TargetedHistory subclasses
    common_kwargs = dict(
        target_snps=500,
        n_haps=8,
        mu=1.5e-8,
        seq_len=1e5,
        N_min=500.0,
        N_max=50000.0,
        T_max_sim=50000,
        n_sim_epochs=25,
    )
    for cls in (ChebyshevHistory, ExponentialHistory, PiecewiseConstantHistory):
        h = cls(**common_kwargs)
        t1, N1 = h.sample_curve(seed=10)
        t2, N2 = h.sample_curve(seed=10)
        assert len(t1) == 25 and len(N1) == 25, f"{cls.__name__}: unexpected curve length"
        assert np.all(np.isfinite(N1)) and np.all(N1 > 0)
        assert np.all(N1 >= common_kwargs['N_min'] - 1e-3) and np.all(N1 <= common_kwargs['N_max'] + 1e-3)
        assert np.allclose(t1, t2) and np.allclose(N1, N2), f"{cls.__name__}: not reproducible with seed"

    # 4. SFS-targeted histories
    n_haps = 8
    neutral_sfs = np.array([1.0 / k for k in range(1, n_haps)], dtype=np.float64)
    neutral_sfs /= neutral_sfs.sum()
    h_cheb_sfs = ChebyshevSFSHistory(target_sfs=neutral_sfs, n_haps=n_haps, N_min=500.0, N_max=50000.0)
    N_grid = h_cheb_sfs.build_Nt(np.zeros(h_cheb_sfs.num_coeffs))
    assert len(N_grid) == len(h_cheb_sfs.t_grid)
    assert np.all(np.isfinite(N_grid)) and np.all(N_grid > 0)

    h_exp_sfs = ExponentialSFSHistory(target_sfs=neutral_sfs, n_haps=n_haps, N_min=500.0, N_max=50000.0)
    N_grid = h_exp_sfs.build_Nt(np.array([np.log(10000.0), 0.0]))
    assert len(N_grid) == len(h_exp_sfs.t_grid)
    assert np.all(np.isfinite(N_grid)) and np.all(N_grid > 0)

    print('[Distributions & Demographic Histories Tests] PASSED!')


def run_stats_and_transforms_test():
    print('Running [Stats & Transforms Tests]...')

    # Hand-crafted 4-haplotype, 4-site alignment
    x = np.array([
        [0, 0, 1, 1],
        [0, 1, 1, 0],
        [1, 1, 0, 0],
        [1, 0, 0, 1],
    ], dtype=np.int8)
    pos = np.array([100, 300, 600, 900], dtype=np.int32)

    # Watterson's theta: S / sum_{k=1}^{n-1} 1/k = 4 / (1 + 1/2 + 1/3) = 4 / (11/6)
    expected_w = 4.0 / (1.0 + 0.5 + 1.0 / 3.0)
    assert np.isclose(watterson_theta(x), expected_w, rtol=1e-5)

    # SFS sums to 1 and has length n_haps - 1
    spec = sfs(x)
    assert spec.shape == (3,)
    assert np.isclose(spec.sum(), 1.0)
    assert np.isclose(spec[1], 1.0)  # all 4 sites have derived count 2

    # theta_pi
    pi_mean, pi_std = theta_pi(x)
    assert pi_mean > 0 and pi_std >= 0

    # Smoke tests on simulated data for allel-backed stats
    sim = MSPrimeSimulator(CONSTANT_CONFIG)
    ret = sim.simulate(seeds=(5, 5))
    x_sim = ret['x']
    pos_sim = (ret['pos'] * sim.L).astype(np.int32)
    td = tajimas_d(x_sim, pos_sim, ploidy=2)
    assert np.isfinite(td)
    ld = ld_stats(x_sim, ploidy=2)
    assert ld.shape == (2,) and np.all(np.isfinite(ld))
    het = het_diversity(x_sim, ploidy=2)
    assert het.shape == (2,) and np.all(np.isfinite(het))

    # SiteDistanceMatrixTransform
    sdmt = SiteDistanceMatrixTransform()
    D_sites = sdmt(ret['ts'])
    n_haps = ret['ts'].num_samples
    assert D_sites.shape == (ret['ts'].num_sites, n_haps * (n_haps - 1) // 2)

    # Alignment transforms
    pos_norm = ret['pos']
    flip_t = Flip()
    x_f, p_f = flip_t(x_sim, pos_norm)
    assert x_f.shape == x_sim.shape
    assert np.all(x_f.sum(axis=0) <= x_f.shape[0] / 2)
    assert np.allclose(pos_norm, p_f)

    shuf = RandomSampleShuffle()
    x_s, p_s = shuf(x_sim, pos_norm)
    assert x_s.shape == x_sim.shape and np.array_equal(p_s, pos_norm)
    assert np.array_equal(np.sort(x_s, axis=0), np.sort(x_sim, axis=0))

    ser = FastSeriate()
    x_ser, p_ser = ser(x_sim, pos_norm)
    assert x_ser.shape == x_sim.shape and np.array_equal(p_ser, pos_norm)

    pad = PadCrop(l_new=32)
    x_p, p_p = pad(x_sim, pos_norm)
    assert x_p.shape == (x_sim.shape[0], 32) and p_p.shape == (32,)

    comp = Compose([RandomSampleShuffle(), PadCrop(l_new=32)])
    x_c, p_c = comp(x_sim, pos_norm)
    assert x_c.shape == (x_sim.shape[0], 32) and p_c.shape == (32,)

    wstats = WindowedStats(stat_names=['theta_pi', 'watterson_theta'], window_size_bp=25000, ploidy=2)
    ws_out = wstats(x_sim, pos_norm, L=sim.L)
    assert isinstance(ws_out, dict)
    assert ws_out['theta_pi'].shape == (4, 2)
    assert ws_out['watterson_theta'].shape == (4,)

    print('[Stats & Transforms Tests] PASSED!')


def run_io_test():
    print('Running [IO & Datasets Tests]...')

    sim = MSPrimeSimulator(CONSTANT_CONFIG)
    ret = sim.simulate(seeds=(99, 99))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # 1. PGTreeSequence save & load
        ts = PGTreeSequence.from_tskit(ret['ts'])
        pgts_path = tmpdir / "test_ts.npz"
        ts.save(str(pgts_path))
        ts_loaded = PGTreeSequence.load(str(pgts_path))
        assert ts.num_trees == ts_loaded.num_trees, "Mismatch in number of trees after load"
        assert ts.snps == ts_loaded.snps, "Mismatch in SNPs after load"
        err = ts.rf_distance(ts_loaded)
        assert err == 0, f"Loaded tree sequence differs structurally from original (RF distance: {err})"

        # 2. VCF write & load round-trip (including missing -1 entries)
        x_vcf = np.array([
            [0, 1, -1, 1],
            [1, 0,  1, 0],
            [0, 1,  0, 1],
            [1, 1,  1, -1],
        ], dtype=np.int8)
        pos_vcf = np.array([100, 250, 500, 900], dtype=np.float32)
        vcf_path = tmpdir / "test.vcf"
        write_vcf(x_vcf, pos_vcf, L=1000, vcf_path=str(vcf_path))
        x_read, pos_read = load_vcf(str(vcf_path))
        assert np.array_equal(x_read, x_vcf), f"VCF round-trip mismatch:\n{x_read}\nvs\n{x_vcf}"
        assert np.allclose(pos_read, pos_vcf)

        # 3. ms write/append & load round-trip
        x_ms = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 0, 1, 1],
            [1, 1, 0, 0],
        ], dtype=np.int32)
        pos_ms = np.array([0.1, 0.25, 0.5, 0.9], dtype=np.float32)
        ms_path = tmpdir / "test.ms"
        write_to_ms(str(ms_path), x_ms, pos_ms)
        with open(ms_path, 'a') as f_ms:
            append_to_ms(f_ms, x_ms, pos_ms)
        X_ms_loaded, _, P_ms_loaded, _ = load_ms(str(ms_path))
        assert len(X_ms_loaded) == 2
        assert np.array_equal(X_ms_loaded[0], x_ms)
        assert len(P_ms_loaded[0]) == len(pos_ms)
        assert np.allclose(P_ms_loaded[0][:-1], pos_ms[:-1], atol=1e-4)

        # 4. HDF5ChunkDataset & HDF5ChunkLoader
        h5_path = tmpdir / "chunks.h5"
        with h5py.File(h5_path, 'w') as f:
            grp = f.create_group('train')
            for i in range(4):
                cg = grp.create_group(f'chunk_{i}')
                cg.create_dataset('x', data=np.ones((3, 8, 16), dtype=np.float32) * i)
                cg.create_dataset('y', data=np.full((3,), i, dtype=np.int64))

        ds = HDF5ChunkDataset(str(h5_path), split='train')
        assert len(ds) == 4
        loader = HDF5ChunkLoader(str(h5_path), split='train', n_chunks=2, shuffle=False)
        batches = list(loader)
        assert len(batches) == 2
        assert batches[0]['x'].shape == (6, 8, 16)
        assert batches[0]['y'].shape == (6,)

        # 5. LiveSimulationDataset
        live_ds = LiveSimulationDataset(
            simulator=MSPrimeSimulator(CONSTANT_CONFIG),
            parse_fn=lambda r: r['x'].shape[0],
            num_simulations=3,
        )
        live_items = list(live_ds)
        assert live_items == [8, 8, 8]

    print('[IO & Datasets Tests] PASSED!')


def run_models_test():
    print('Running [PyTorch Models Smoke Tests]...')

    torch.manual_seed(0)

    # 1. MLP
    mlp = MLP(input_dim=16, output_dim=4, dim=32, n_blk=2)
    out = mlp(torch.randn(3, 16))
    assert out.shape == (3, 4) and torch.isfinite(out).all()

    # 2. RNNEstimator
    rnn = RNNEstimator(in_dim=8, out_dim=3, hidden_size=16, global_shape=0, n_heads=2, num_layers=1)
    out = rnn(torch.randn(2, 10, 8), ls=torch.tensor([10, 8]))
    assert out.shape == (2, 3) and torch.isfinite(out).all()

    # 3. UNet & NestedUNet
    unet = UNet(num_classes=2, input_channels=3)
    out = unet(torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 2, 32, 32) and torch.isfinite(out).all()

    nunet = NestedUNet(num_classes=2, input_channels=3, filter_multiplier=0.25, small=True)
    out = nunet(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 2, 32, 32) and torch.isfinite(out).all()

    # 4. ResNet18 (custom in_channels & num_classes)
    rn = resnet18(pretrained=False, in_channels=2, num_classes=5)
    out = rn(torch.randn(2, 2, 32, 32))
    assert out.shape == (2, 5) and torch.isfinite(out).all()

    # 5. GATSeqClassifier
    from torch_geometric.data import Batch, Data
    e_single = torch.tensor(
        [[0, 1, 2, 3, 4, 5],
         [4, 4, 5, 5, 6, 6]],
        dtype=torch.long,
    )
    pyg_batch = Batch.from_data_list([
        Data(x=torch.randn(7, 2), edge_index=e_single),
        Data(x=torch.randn(7, 2), edge_index=e_single),
        Data(x=torch.randn(7, 2), edge_index=e_single),
        Data(x=torch.randn(7, 2), edge_index=e_single),
    ])
    pyg_batch.batch_indices = [torch.tensor([0, 1]), torch.tensor([2, 3])]
    gat = GATSeqClassifier(
        n_classes=3,
        in_dim=2,
        gcn_dim=16,
        n_gcn_layers=2,
        num_gru_layers=1,
        hidden_size=16,
        L=2,
        n_heads=2,
        skip_info=True,
        skip_global=True,
    )
    out = gat(pyg_batch.x, pyg_batch.edge_index, pyg_batch, torch.zeros(2, 2, 2), torch.zeros(2, 2))
    assert out.shape == (2, 3) and torch.isfinite(out).all()

    print('[PyTorch Models Smoke Tests] PASSED!')


# infer a tree sequence via Relate
def run_relate_test():
    print('Running [inference: relate]...')

    config_content = """[base]
mu = 1.5e-8
r = 1.007e-8
L = 1000000
ploidy = 2

[samples]
pop1 = {'N0': 10000, 'n': 2}
"""
    simulator = MSPrimeSimulator(config_content)
    ret = simulator.simulate()

    mu = simulator.mu
    r = simulator.r
    N = 10000

    ts_est = relate(ret['x'], ret['pos'], ret['x'].shape[0], mu, r, 1e6, N, verbose=True)
    ts = PGTreeSequence.from_tskit(ret['ts'])

    print(sum(ts_est.snps), sum(ts.snps))
    print('[inference: relate] SUCCESS!')

    print('Running [ts comparisons: relate]')
    print('kc err = {}'.format(ts_est.kc_distance(ts)))
    print('rf err = {}'.format(ts_est.rf_distance(ts)))
    print('rms log coal err = {}'.format(ts_est.rms_log_coal_error(ts)))
    print('chamfer err = {}'.format(ts_est.breakpoint_chamfer_distance(ts)))
    print('[ts comparisons: relate] SUCCESS!')


def run_singer_test():
    print('Running [inference: singer]...')

    config_content = """[base]
mu = 1.5e-8
r = 1.007e-8
L = 1000000
ploidy = 2

[samples]
pop1 = {'N0': 10000, 'n': 2}
"""
    simulator = MSPrimeSimulator(config_content)
    ret = simulator.simulate()

    mu = simulator.mu
    r = simulator.r
    L = 1e6

    ts_est = next(singer(ret['x'], ret['pos'], mu, r, L))
    ts = PGTreeSequence.from_tskit(ret['ts'], positions=ret['pos'] * L)

    print('[inference: singer] SUCCESS!')

    print('Running [ts comparisons: singer]')
    print('kc err = {}'.format(ts_est.kc_distance(ts)))
    print('rf err = {}'.format(ts_est.rf_distance(ts)))
    print('rms log coal err = {}'.format(ts_est.rms_log_coal_error(ts)))
    print('chamfer err = {}'.format(ts_est.breakpoint_chamfer_distance(ts)))
    print(ts.num_trees, ts_est.num_trees)
    print('[ts comparisons: singer] SUCCESS!')


FAST_TESTS = [
    'conversion',
    'pgml',
    'trees',
    'histories',
    'stats',
    'io',
    'models',
]

TEST_RUNNERS = {
    'conversion': run_conversion_test,
    'pgml': run_pgml_test,
    'trees': run_trees_and_distances_test,
    'histories': run_histories_and_distributions_test,
    'stats': run_stats_and_transforms_test,
    'io': run_io_test,
    'models': run_models_test,
    'simulators': run_simulator_tests,
    'relate': run_relate_test,
    'singer': run_singer_test,
}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run unit and integration tests for popgenml.")
    parser.add_argument(
        '-t', '--test',
        type=str,
        choices=list(TEST_RUNNERS.keys()) + ['fast', 'all'],
        default='all',
        help=(
            "Specify which test suite to run. "
            "Use 'fast' for all CPU unit tests, 'all' for everything (default: all)."
        ),
    )

    args = parser.parse_args()

    if args.test == 'fast':
        selected = FAST_TESTS
    elif args.test == 'all':
        selected = list(TEST_RUNNERS.keys())
    else:
        selected = [args.test]

    for name in selected:
        TEST_RUNNERS[name]()
        print()
