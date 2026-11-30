import numpy as np
import pytest
from ma432_barriers import Model, simulate, summarize, wilson_interval


def test_theory_independent_reference():
    model = Model()
    probabilities = [model.theoretical(s)[0] for s in (.1,.2,.3)]
    assert all(0 < p < 1 for p in probabilities)
    assert probabilities == [probabilities[0]]*3
    assert probabilities[0] == pytest.approx(.5250418623166554)
    assert model.theoretical(.1)[1] == pytest.approx(1.0041929691623814)
    assert model.theoretical(.1)[1] == pytest.approx(4*model.theoretical(.2)[1])
    assert Model(100,50,200).theoretical(.2)[0] == pytest.approx(.5)


def test_reproducibility_and_invariants():
    a = simulate(.2, 2000, 252, .537, 123)
    b = simulate(.2, 2000, 252, .537, 123)
    np.testing.assert_equal(a,b)
    times, hit = a
    assert set(hit) <= {-1,0,1}
    assert not np.any((hit==1)&(hit==-1))
    assert np.all(np.isnan(times[hit==0]))
    assert np.all((times[hit!=0]>0)&(times[hit!=0]<=.537))
    assert not np.array_equal(hit,simulate(.2,2000,252,.537,124)[1])


def test_no_exits_and_partial_final_step():
    times, hit = simulate(1e-10,100,252,.001,0)
    assert np.all(hit==0)
    row = summarize(times,hit,1e-10,252,.001,0)
    assert row['unresolved_fraction']==1
    assert np.isnan(row['target_probability_given_resolved'])
    assert np.isnan(row['mean_exit_years_given_resolved'])
    times, hit = simulate(100,100,252,.001,0)
    assert np.all(times[hit!=0]==.001)


def test_wilson_known_values():
    assert wilson_interval(50,100) == pytest.approx((.4038315303659956,.5961684696340044))
    assert wilson_interval(0,10)[0] == 0
    assert wilson_interval(10,10)[1] == pytest.approx(1)


@pytest.mark.parametrize('kwargs',[{'sigma':0},{'sigma':float('nan')},{'sigma':.2,'n_paths':0}, {'sigma':.2,'steps_per_year':0},{'sigma':.2,'horizon':-1}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError): simulate(**kwargs)


def test_invalid_barriers():
    with pytest.raises(ValueError): Model(100,110,90)


def test_empirical_sanity_and_resolution():
    # Independent simulations, generous 5-SE allowance, not exact monotonicity.
    n = 30000
    p, mean = Model().theoretical(.2)
    coarse_t, coarse_h = simulate(.2,n,252,8,817)
    fine_t, fine_h = simulate(.2,n,2520,8,818)
    assert np.all(coarse_h!=0) and np.all(fine_h!=0)
    assert abs(np.mean(fine_h==1)-p) < 5*np.sqrt(p*(1-p)/n)+.005
    fine_se = fine_t.std(ddof=1)/np.sqrt(n)
    coarse_se = coarse_t.std(ddof=1)/np.sqrt(n)
    assert abs(fine_t.mean()-mean) < .03+5*fine_se
    assert abs(fine_t.mean()-mean) < abs(coarse_t.mean()-mean)+5*np.hypot(fine_se,coarse_se)
