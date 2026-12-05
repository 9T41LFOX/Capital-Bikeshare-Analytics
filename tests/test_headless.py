import matplotlib


def test_tests_run_with_the_headless_backend():
    import matplotlib.pyplot as plt
    assert matplotlib.get_backend().lower() == "agg"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    plt.close(fig)                       # would raise on a machine whose GUI toolkit is broken if a GUI backend were active
