"""Shared blackboard (``CANVAS``) for inter-agent state persistence in DREAMS.

Agents (``Supervisor``, ``DFT_Agent``, and ``HPC_Agent``) do not share full
conversation histories directly. Instead, they exchange file paths, job queues
(``ready_to_run_job_list``, ``finished_job_list``), and intermediate numerical
results through the module-level :data:`CANVAS` singleton. Every write persists
the state to ``canvas.pickle`` and a human-readable ``canvas.pickle.txt`` inside
the active working directory.
"""

import pickle
from ase.io import read
import os


def myDictPP(myDict, indent=4, nindent=0, toDisk=False, filename=None):
    """Pretty-print a nested dictionary to stdout and optionally write it to disk.

    Args:
        myDict (dict): Dictionary to display.
        indent (int): Spaces per indentation level. Defaults to 4.
        nindent (int): Starting indentation depth. Defaults to 0.
        toDisk (bool): If True, truncates ``filename`` and writes the output there.
        filename (str | None): Destination text file path when ``toDisk`` is True.
    """
    # remove canvas.txt if it exists
    if toDisk:
        with open(filename, 'w') as f:
            f.write("")
    _myDictPP(myDict, indent, nindent, toDisk, filename)

def _myDictPP(myDict, indent=4, nindent=0, toDisk=False, filename=None):
    """Recursive helper used by :func:`myDictPP` to format nested dictionaries."""
    print('{')
    if toDisk:
        with open(filename, 'a') as f:
            f.write("{\n")
    for k, v in myDict.items():
        print(" " * indent * nindent, end="")
        if toDisk:
            with open(filename, 'a') as f:
                f.write(" " * indent * nindent)
        if isinstance(v, dict):
            print(repr(k) + ": ", end="")
            if toDisk:
                with open(filename, 'a') as f:
                    f.write(repr(k) + ": ")
            _myDictPP(v, indent, nindent+1, toDisk=toDisk, filename=filename)
        else:
            print(repr(k) + ": " + repr(v) + ",")
            if toDisk:
                with open(filename, 'a') as f:
                    f.write(repr(k) + ": " + repr(v) + ",\n")
    print(" " * indent * nindent + "}")
    if toDisk:
        with open(filename, 'a') as f:
            f.write(" " * indent * nindent + "}\n")

class myCANVAS():
    """Key-value blackboard shared across DREAMS agents with disk persistence.

    Special keys enforced by :meth:`write`:
        * ``ready_to_run_job_list``: must be a ``list[str]`` of QE input filenames.
        * ``finished_job_list``: read-only via :meth:`write` (updated internally by
          ``submit_and_monitor_job``) and formatted as ``{index: filename}`` on read.
    """
        
    def __init__(self, working_directory = os.getcwd()):
        """Initialize an empty canvas bound to ``working_directory``."""
        self.SpecialKeys = ["ready_to_run_job_list", "finished_job_list"]
        self.canvas = {}
        self.working_directory = working_directory
    
    def set_working_directory(self, working_directory):
        """Update the directory where ``canvas.pickle`` and ``canvas.pickle.txt`` are saved."""
        self.working_directory = working_directory
    
    def inspect(self):
        """Return a list of all keys currently stored on the canvas."""
        return list(self.canvas.keys())
    
    def read(self, key):
        """Read the string representation of ``key`` from the canvas.

        For ``finished_job_list``, returns a repr of ``{index: job_name}`` so agents
        can reference finished jobs by integer index.

        Args:
            key (str): Canvas key to retrieve.

        Returns:
            str: Stored value representation, or an informative message if empty/missing.
        """
        if len(self.canvas) == 0:
            return "Canvas is empty"
        notFoundMsg = f"Key '{key}' not found. Please choose from {list(self.canvas.keys())}"
        
        if key == "finished_job_list":
            # turn list into a dict where the key is the index and the value is the job name
            returning_finished_job_list = {i: job for i, job in enumerate(self.canvas[key])}
            return repr(returning_finished_job_list)
        
        return f"{self.canvas.get(key, notFoundMsg)}"
        
    def write(self, key, value, overwrite=False):
        """Store ``value`` under ``key`` and persist the canvas to disk.

        Persists both binary ``canvas.pickle`` and readable ``canvas.pickle.txt`` in
        ``self.working_directory``.

        Args:
            key (str): Key name to write.
            value (Any): Value to store (must be ``list[str]`` for ``ready_to_run_job_list``).
            overwrite (bool): Whether to replace an existing key. Defaults to False.

        Returns:
            str: Status message indicating success, read-only rejection, or key conflict.
        """
        writeDir = os.path.join(self.working_directory, 'canvas.pickle')
        # if key not in self.canvas:
        
        if key in self.SpecialKeys:
            if key == "finished_job_list":
                return f"Key '{key}' is read-only and cannot be overwritten."
            assert isinstance(value, list), f"Value for key '{key}' must be a list."
            assert all(isinstance(i, str) for i in value), f"All elements in the list for key '{key}' must be strings of job names."
            
        if key not in self.canvas.keys():
            self.canvas[key] = value
            with open(writeDir, 'wb') as f:
                pickle.dump(self.canvas, f)
            print("##################### CANVAS #######################")
            myDictPP(self.canvas, toDisk=True, filename=writeDir+'.txt')
            print("################### CANVAS END #####################")    
            return f"Key '{key}' successfully added."
        elif overwrite:
            self.canvas[key] = value
            with open(writeDir, 'wb') as f:
                pickle.dump(self.canvas, f)    
            print("##################### CANVAS #######################")
            myDictPP(self.canvas, toDisk=True, filename=writeDir+'.txt')
            print("################### CANVAS END #####################")   
            return f"Key '{key}' successfully overwritten."
        else:
            return f"Key '{key}' already exists. Please choose a different key. If you want to overwrite the value, set the 'overwrite' flag to True."
    
CANVAS = myCANVAS()

if __name__ == "__main__":
    print(CANVAS.inspect())
    print(CANVAS.write('test', 'test value3'))
    print(CANVAS.write('test2', 'test2 value3', overwrite=True))
    tmp = read("/nfs/turbo/coe-venkvis/ziqiw-turbo/material_agent/Rb-BCC-plan/Rb_bcc_k_0.5_ecutwfc_70.in.pwo")
    print(CANVAS.write('Rb_bcc_k_0.5_ecutwfc_70', tmp))
    dd = {'a': 1, 'b': 2}
    ddd = {'c': 3, 'd': 4, 'dd': dd}
    ll = [1, 2, 3, 4, dd, ddd]
    print(CANVAS.write('dict', dd))
    print(CANVAS.write('dict2', ddd))
    print(CANVAS.write('list', ll))
    print(CANVAS.inspect())

    loaded = pickle.load(open('canvas.pickle', 'rb'))
    myDictPP(pickle.load(open('canvas.pickle', 'rb')))
    print(loaded == CANVAS.canvas)
    
    

    
