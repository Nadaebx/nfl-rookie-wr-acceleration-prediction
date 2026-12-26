"""Fallback execution in a fresh IPython process when Jupyter sockets are blocked.
Generates the notebook with jupytext, then executes each code cell in sequence.
Does not edit notebook source by hand. Prefer nbconvert on a normal machine.
"""
import sys
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

path=Path(sys.argv[1]).resolve()
nb=nbformat.read(path,as_version=4)
shell=InteractiveShell.instance()
count=0
for cell in nb.cells:
    if cell.cell_type!='code':continue
    count+=1
    print('Executing cell',count,flush=True)
    with capture_output(display=True) as captured:
        result=shell.run_cell(cell.source)
    if not result.success:
        print(captured.stdout,captured.stderr)
        result.raise_error()
    cell.execution_count=count
    cell.outputs=[]
    for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
        if value:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=value))
    for output in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
nbformat.validate(nb)
nbformat.write(nb,path)
print('Saved outputs for',count,'cells')
