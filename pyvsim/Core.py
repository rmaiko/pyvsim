"""
.. module :: Core
    :platform: Unix, Windows
    :synopsis: Base classes for making pyvsim work
    
This module exists only to store the two classes that are used everywhere in
the program to define standard behaviors such as:

* Visitor pattern (for traversing object tree)
* Serialization (to files and to databases)
* Identification of objects (required by serializer)
    
.. moduleauthor :: Ricardo Entz <maiko at thebigheads.net>

.. license::
    PyVSim v.1
    Copyright 2013 Ricardo Entz
    
    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at
    
        http://www.apache.org/licenses/LICENSE-2.0
    
    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
"""
import json
import os
import numpy as np

LIBRARY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "library")

class PyvsimObject(object):
    """
    This is the base class of the program. It is used to implement the following
    behaviors:
    
    * Serialization (via the __getstate__ method)
    * Visitor pattern 
    * Identification and naming of objects
    """
    instanceCounter          = 0

    def __init__(self):
        self._id                           = PyvsimObject.instanceCounter
        
        #: Name of the object, used for displaying and referencing the object
        self.name                          = str(self._id)
        self.name = str(id(self))
        PyvsimObject.instanceCounter      += 1
        #: Fields to be excluded in the serialization process, empty list by default
        self.transientFields               = []
        
    @property
    def id(self):               return self._id

    def __getstate__(self):
        """
        This function provides the infrastructure for transient fields (those
        which are not serialized) which works both for builtin python pickle
        and pyvsimJSON.
        
        Returns
        -------
        mydict : dict
            Persistence dictionary, with transient fields set to None
        """
        mydict = self.__dict__
        for key in self.transientFields:
            mydict[key] = None
        return mydict
    
    def acceptVisitor(self, visitor):
        """
        This method is a provision for the `Visitor Pattern 
        <http://http://en.wikipedia.org/wiki/Visitor_pattern>`_ and is used
        for traversing the tree.
        
        Some possible uses are the display or the saving routine.
        
        *If you are inheriting from this class* and your node is non-terminal,
        please override this method
        
        Parameters
        ----------
        visitor 
            an object inheriting from :doc:`Visitor`
        """
        visitor.visit(self)
        
    def __repr__(self):
        """
        Generates a unique string to identify the object
        """
        return (self.name+" - PYVSIMOBJECT%%" + str(type(self)) +
                "%%IDNUMBER%%" + str(self.id))

    
class PyvsimDatabasable(PyvsimObject):
    """
    This class provides another serialization method for some objects: a
    library of named parameter sets, stored as JSON files in the
    ``pyvsim/library`` folder (one file per category, named after
    ``dbName``, e.g. ``glass.json``).
    """
    def __init__(self):
        #: Names of the attributes stored in the library
        self.dbParameters       = None
        #: Library category, which is also the file name (without .json)
        self.dbName             = None
        self.name               = None

    def _libraryFile(self):
        return os.path.join(LIBRARY_DIR, self.dbName + ".json")

    def _readLibrary(self):
        try:
            with open(self._libraryFile()) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def fetchFromDB(self, name):
        """
        Redefines the current object with the parameters stored in the
        library under the given name.

        Parameters
        ----------
        name : str
            The library entry, as listed by listDB

        Raises
        ------
        KeyError
            If there is no such entry, or it lacks a parameter defined in
            self.dbParameters
        """
        library = self._readLibrary()
        if name not in library:
            raise KeyError("No entry %r in %s; available: %s" %
                           (name, self._libraryFile(), sorted(library)))
        for key in self.dbParameters:
            value = library[name][key]
            if isinstance(self.__dict__.get(key), np.ndarray):
                value = np.array(value)
            self.__dict__[key] = value
        self.name = name

    def listDB(self):
        """
        Returns the names of the library entries in the category of the
        object. E.g.: using this method in a Glass material will list only
        the available glasses, etc.

        Returns
        -------
        dblist : list
            Sorted list of entry names
        """
        return sorted(self._readLibrary())

    def contributeToDB(self, overwrite = False):
        """
        Stores the current object parameters in the library file, under the
        object name. Commit the changed file to share the entry.

        Parameters
        ----------
        overwrite : boolean
            If False, will not allow an existing entry to be modified.

        Raises
        ------
        ValueError
            When an entry with the same name already exists in the library
        """
        library = self._readLibrary()
        if self.name in library and not overwrite:
            raise ValueError("Entry %r already exists in %s" %
                             (self.name, self._libraryFile()))
        library[self.name] = self._dbdict()
        with open(self._libraryFile(), "w") as f:
            json.dump(library, f, indent = 2, sort_keys = True)
            f.write("\n")

    def _dbdict(self):
        """
        Creates a dict only with the object entries that should be stored in
        the library. These entries are defined in self.dbParameters.

        Returns
        -------
        dbdict : dict
            A JSON serializable dict with entries defined in self.dbParameters
        """
        dbdict = {}
        for key in self.dbParameters:
            value = self.__dict__[key]
            dbdict[key] = value.tolist() if isinstance(value, np.ndarray) else value
        return dbdict
