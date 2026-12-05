import numpy as np
import pytest

from layernorm_consensus.dynamics import (BOUNDARY,E,P,Q,ambient_l2_step,center,chart,
    energy,evolve_pairs,normalize,physical,physical_layernorm_step,reduced_step,
    spectrum,tangent_derivative)
from layernorm_consensus.metrics import classify,terminal_errors,wilson


@pytest.mark.parametrize("degrees",[0,45,BOUNDARY,55,90])
def test_basis_spectrum_and_constraints(degrees):
    assert np.allclose(Q.T@Q,np.eye(2),atol=1e-15)
    assert np.max(np.abs(Q.T@E)) < 1e-15
    f,a = spectrum(degrees,exact_boundary=degrees==BOUNDARY)
    np.testing.assert_allclose(np.linalg.eigvalsh(f),[-1,2,3],atol=2e-15)
    np.testing.assert_allclose(Q.T@f@Q,a,atol=3e-15)
    u = normalize(np.random.default_rng(2).normal(size=(8,2,2)))
    x = physical_layernorm_step(physical(u),f)
    assert np.max(np.abs(x.mean(axis=-1))) < 1e-15
    np.testing.assert_allclose(np.linalg.norm(x,axis=-1),np.sqrt(3),atol=1e-15)
    if degrees==BOUNDARY:
        assert a[1,1] == 0.0 and np.linalg.det(a)==0


@pytest.mark.parametrize("epsilon",[0,.01,.2,.5])
@pytest.mark.parametrize("degrees",[0,45,BOUNDARY,90])
def test_direct_reduced_equivalence(degrees,epsilon):
    f,a = spectrum(degrees,exact_boundary=degrees==BOUNDARY)
    u = np.random.default_rng(3).normal(size=(11,5,2))
    if epsilon==0:
        u = normalize(u)
    for _ in range(8):
        direct = physical_layernorm_step(physical(u),f,epsilon=epsilon)
        u = reduced_step(u,a,epsilon=epsilon)
        assert np.max(np.abs(direct-physical(u))) < 1e-12


def test_common_sign_and_source_antipodes():
    u = np.array([[[1.,0.],[-1.,0.]], [[1.,0.],[1.,0.]], [[-1.,0.],[-1.,0.]]])
    np.testing.assert_array_equal(classify(u),[1,0,0])
    assert terminal_errors(u)[0][0] == 2
    np.testing.assert_allclose(reduced_step(u,np.diag([3.,-1.])),u,atol=1e-15)
    x = physical(u)
    np.testing.assert_array_equal(classify(x/np.sqrt(3),principal=P),[1,0,0])


def test_batch_isolation_token_equivariance():
    rng = np.random.default_rng(5)
    u = normalize(rng.normal(size=(6,5,3)))
    a = np.array([[2.,.3,.1],[.3,1.,-.2],[.1,-.2,-1.]])
    out = reduced_step(u,a)
    np.testing.assert_allclose(out,np.concatenate([reduced_step(row[None],a) for row in u]),atol=1e-15)
    np.testing.assert_allclose(out[:,::-1],reduced_step(u[:,::-1],a),atol=1e-15)


@pytest.mark.parametrize("diagonal",[False,True])
def test_fast_pairs_trajectories_and_labels(diagonal):
    rng = np.random.default_rng(7)
    u = normalize(rng.normal(size=(17,2,3)))
    a = np.diag([3.,1.,-2.]) if diagonal else np.array([[2.,.4,.3],[.4,1.,-.2],[.3,-.2,-1.]])
    fast = evolve_pairs(u,a,[1,20,2000])
    for layer in range(1,2001):
        u = reduced_step(u,a)
        if layer in fast:
            np.testing.assert_allclose(fast[layer],u,atol=1e-12)
            np.testing.assert_array_equal(classify(fast[layer]),classify(u))


def test_nondiagonal_derivative_and_energy():
    rng = np.random.default_rng(12)
    a = np.array([[2.8,.4,.1],[.4,.7,-.3],[.1,-.3,-1.]])
    u = normalize(rng.normal(size=(12,5,3)))
    w = rng.normal(size=u.shape)
    w -= u*np.sum(u*w,axis=-1,keepdims=True)
    w /= np.sqrt(np.mean(np.sum(w*w,axis=-1),axis=1))[:,None,None]
    h = 1e-6
    up,um = normalize(u+h*w),normalize(u-h*w)
    np.testing.assert_allclose(np.linalg.norm(up,axis=-1),1,atol=1e-15)
    fd = (reduced_step(up,a)-reduced_step(um,a))/(2*h)
    error = np.sqrt(np.mean(np.sum((fd-tangent_derivative(u,w,a))**2,axis=-1),axis=1))
    assert max(error) < 1e-7
    v = reduced_step(u,a)
    slack = energy(v,a)-energy(u,a)-(1-.1*np.linalg.norm(a,2))/.1*np.mean(np.sum((v-u)**2,axis=-1),axis=1)
    assert min(slack) >= -1e-12


@pytest.mark.parametrize("kappa",[2.,0.,-1.])
def test_antipodal_local_multiplier(kappa):
    base = np.array([[[1.,0.],[-1.,0.]]])
    w = np.array([[[0.,1.],[0.,1.]]])
    h = 1e-6
    a = np.diag([3.,kappa])
    df = (reduced_step(normalize(base+h*w),a)-reduced_step(normalize(base-h*w),a))/(2*h)
    assert abs(np.sum(df*w)/np.sum(w*w)-(1+.1*kappa)) < 1e-7


@pytest.mark.parametrize("epsilon",[.01,.2,.5])
def test_positive_epsilon_all_modes(epsilon):
    a = np.diag([3.,.5])
    r = np.sqrt(1-epsilon/1.3**2)
    u = np.array([[[r,0.],[r,0.]]])
    np.testing.assert_allclose(reduced_step(u,a,epsilon=epsilon),u,atol=1e-15)
    h = 1e-6
    for axis,signs,pred in [(1,[1,1],1.05/1.3),(1,[1,-1],1/1.3),
                            (0,[1,1],epsilon/1.3**2),(0,[1,-1],epsilon/1.3**3)]:
        w = np.zeros_like(u)
        w[0,:,axis] = signs
        df = (reduced_step(u+h*w,a,epsilon=epsilon)-reduced_step(u-h*w,a,epsilon=epsilon))/(2*h)
        assert abs(np.sum(df*w)/np.sum(w*w)-pred) < 1e-7
    np.testing.assert_array_equal(reduced_step(np.zeros_like(u),a,epsilon=epsilon),0)


def test_grid_orientation_and_known_fixed_sets():
    alpha = np.linspace(-.7,.7,11)
    s = np.linspace(-.35,.35,11)
    aa,ss = np.meshgrid(alpha,s,indexing="xy")
    grid = chart(aa,ss).reshape(11,11,2,2)
    np.testing.assert_array_equal(grid[2,8],chart(alpha[8],s[2])[0])
    u = chart(0.,s)
    np.testing.assert_allclose(reduced_step(u,np.diag([3.,0.])),u,atol=2e-16)
    u = chart(alpha,0.)
    np.testing.assert_allclose(reduced_step(u,np.diag([3.,2.])),u,atol=2e-16)


def test_invalid_parameters_and_strict_thresholds():
    with pytest.raises(ValueError,match="Undefined ideal"):
        normalize(np.zeros((1,2,2)))
    with pytest.raises(ValueError):
        normalize(np.ones((2,2)))
    with pytest.raises(ValueError):
        normalize(np.ones((1,2,2)),epsilon=-1)
    with pytest.raises(ValueError):
        spectrum(45,exact_boundary=True)
    u = chart(.1,.12)
    tol = terminal_errors(u)[1][0]
    assert classify(u,tolerance=tol)[0] == 2
    low,high = wilson(0,1024)
    assert abs(low) < 1e-15 and high > 0


def test_apparent_opposition_is_not_an_early_stopping_rule():
    initial = chart(.1,1e-7)
    snapshots = evolve_pairs(initial,np.diag([3.,.5]),[1,2000])
    assert classify(snapshots[1])[0] == 1
    assert classify(snapshots[2000])[0] == 0
