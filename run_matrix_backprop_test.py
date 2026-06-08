import re
from pathlib import Path

NOTEBOOK_PATH = Path('neural-network_by.ipynb')


def load_notebook_code(notebook_path):
    text = notebook_path.read_text(encoding='utf-8')
    python_cells = re.findall(
        r'<VSCode\.Cell[^>]*language="python"[^>]*>(.*?)</VSCode\.Cell>',
        text,
        flags=re.S,
    )
    code = '\n\n'.join(cell.strip() for cell in python_cells)
    namespace = {}
    exec(code, namespace)
    return namespace


def make_dummy_batch(batch_size=5):
    X = np.random.randn(784, batch_size)
    Y = np.zeros((10, batch_size))
    labels = np.random.randint(0, 10, size=batch_size)
    Y[labels, np.arange(batch_size)] = 1.0
    mini_batch = [
        (X[:, i].reshape((784, 1)), Y[:, i].reshape((10, 1)))
        for i in range(batch_size)
    ]
    return mini_batch, X, Y


def main():
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f'Notebook not found: {NOTEBOOK_PATH}')

    ns = load_notebook_code(NOTEBOOK_PATH)
    init_network = ns['init_network']
    stochastic_gradient_descent = ns['stochastic_gradient_descent']
    backprop = ns['backprop']

    nn = init_network([784, 30, 10])
    mini_batch, X, Y = make_dummy_batch(batch_size=5)

    old_weights = [w.copy() for w in nn.weights]
    old_biases = [b.copy() for b in nn.biases]

    stochastic_gradient_descent(nn, mini_batch, eta=3.0)

    changed = any(not np.allclose(w_old, w_new) for w_old, w_new in zip(old_weights, nn.weights))
    changed |= any(not np.allclose(b_old, b_new) for b_old, b_new in zip(old_biases, nn.biases))

    if not changed:
        raise AssertionError('Weights or biases did not change after mini-batch SGD update.')

    nabla_b, nabla_w = backprop(nn, X, Y)
    assert len(nabla_b) == len(nn.biases)
    assert len(nabla_w) == len(nn.weights)

    print('Matrix backprop test passed.')


if __name__ == '__main__':
    main()
