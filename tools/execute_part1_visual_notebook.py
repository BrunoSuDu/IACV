"""Execute the new notebook with the existing project Python, then export HTML."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
os.environ['IPYTHONDIR'] = str(ROOT / 'tmp/part1_notebook_ipython')
os.environ['MPLCONFIGDIR'] = str(ROOT / 'tmp/part1_notebook_matplotlib')
import json
import time
import nbformat
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from traitlets.config import Config
from matplotlib_inline.backend_inline import configure_inline_support
import matplotlib

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'notebooks/PART1_RESULTS_ANALYSIS.ipynb'
book = nbformat.read(PATH, as_version=4)
start = time.monotonic()
config = Config()
config.HistoryManager.hist_file = ':memory:'
shell = InteractiveShell.instance(config=config)
backend = 'module://matplotlib_inline.backend_inline'
matplotlib.use(backend)
configure_inline_support(shell, backend)
count = 0
try:
    print('Executing every cell in one IPython context with the project .venv...', flush=True)
    for i, cell in enumerate(book.cells):
        if cell.cell_type != 'code':
            continue
        count += 1
        cell.execution_count = count
        cell.outputs = []
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(cell.source, store_history=False)
        for name, value in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
            if value:
                cell.outputs.append(nbformat.v4.new_output('stream', name=name, text=value))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output('display_data', data=output.data, metadata=output.metadata))
        error = result.error_before_exec or result.error_in_exec
        if error:
            raise RuntimeError(f'Notebook cell {i+1} failed: {error}') from error
        print(f'Cell {i+1}/{len(book.cells)} completed; {time.monotonic()-start:.1f}s', flush=True)
    import ipywidgets
    book.metadata['widgets'] = {'application/vnd.jupyter.widget-state+json': ipywidgets.Widget.get_manager_state(drop_defaults=True)}
    book.metadata['part1_analysis']['validation_execution'] = 'all code cells in a shared IPython context using the project .venv; Jupyter TCP kernel startup unavailable in runner'
finally:
    nbformat.write(book, PATH)

nbformat.validate(book)
exporter = HTMLExporter(template_name='lab', exclude_input=True)
html, _ = exporter.from_notebook_node(book, resources={'metadata': {'name': 'Part 1 Results Analysis'}})
PATH.with_suffix('.html').write_text(html, encoding='utf-8')
images = sum('image/png' in output.get('data', {}) for cell in book.cells for output in cell.get('outputs', []))
errors = [output for cell in book.cells for output in cell.get('outputs', []) if output.output_type == 'error']
assert not errors
print(f'COMPLETE: {len(book.cells)} cells; {images} embedded figures; {time.monotonic()-start:.1f}s', flush=True)
print(f'Notebook: {PATH.stat().st_size:,} bytes; HTML: {PATH.with_suffix(".html").stat().st_size:,} bytes', flush=True)
