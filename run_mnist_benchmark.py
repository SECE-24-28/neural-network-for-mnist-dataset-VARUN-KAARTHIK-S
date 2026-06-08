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


def main():
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f'Notebook not found: {NOTEBOOK_PATH}')

    ns = load_notebook_code(NOTEBOOK_PATH)
    load_data_wrapper = ns['load_data_wrapper']
    init_network = ns['init_network']
    learn = ns['learn']
    evaluate = ns['evaluate']

    print('Loading MNIST data...')
    training_data, validation_data, test_data = load_data_wrapper()

    nn = init_network([784, 30, 10])
    epochs = 3
    mini_batch_size = 10
    learning_rate = 3.0

    print('Starting benchmark training...')
    learn(nn, training_data, epochs, mini_batch_size, learning_rate, test_data)

    test_accuracy = 100.0 * evaluate(nn, test_data) / len(test_data)
    val_accuracy = 100.0 * evaluate(nn, validation_data) / len(validation_data)
    print(f'Benchmark complete. Test accuracy: {test_accuracy:.2f}%, Validation accuracy: {val_accuracy:.2f}%')


if __name__ == '__main__':
    main()
