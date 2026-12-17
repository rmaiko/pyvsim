"""
.. module :: Primitives
    :platform: Unix, Windows
    :synopsis: Classes representing materials
    
The objective of these classes is to provide models for materials, so that a 
new material can be described by a set of coefficients and stored in the 
database. If a new behavior is needed and cannot be reproduced with these
classes, they must be extended.
    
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
import numpy as np
from . import Core

class Material(Core.PyvsimDatabasable):
    def __init__(self):
        Core.PyvsimObject.__init__(self)
        Core.PyvsimDatabasable.__init__(self)
        self.name           = 'Material property '+str(self.id)
        self.source         = "None"   
        
    def refractiveIndex(self, wavelength, position = None):
        raise NotImplementedError

class IdealMaterial(Material):
    def __init__(self, value = 1):
        Material.__init__(self)
        self.dbParameters   = ["name",
                               "value"]
        self.name                     = 'Ideal Material'
        self.source                   = "constant refractive index"
        self.value                    = value
        
    def refractiveIndex(self,wavelength):            
        return self.value

class Glass(Material):
    def __init__(self, coeffs = None):
        Material.__init__(self)
        self.dbName     = "glass"
        self.dbParameters   = ["name",
                               "source",
                               "refractiveIndexConstants"]
        self.name    = 'Schott N-BK7 Borosilicate Crown Glass'    
        if coeffs is None:
            # Add coefficients of BK7 crown glass
            self.source  = "http://www.us.schott.com/advanced_optics/english/download/index.html"
            coeffs = np.array([[1.03961212, 0.00600069867],
                               [0.23179234, 0.02001791440],
                               [1.01046945, 103.560653000]])
        self.refractiveIndexConstants = coeffs
        
    def refractiveIndex(self,wavelength):
        Nc = np.size(self.refractiveIndexConstants,0)
        w2 = (wavelength*1e6) ** 2                 
        return np.sqrt(1 +
               np.sum((w2 * self.refractiveIndexConstants[:,0].reshape(Nc,1,1)) /
                      (w2 - self.refractiveIndexConstants[:,1].reshape(Nc,1,1)),
                          0)).squeeze()

class Plastic(Material):
    def __init__(self, coeffs = None):
        Material.__init__(self)
        self.dbName         = "plastic"
        self.dbParameters   = ["name",
                               "source",
                               "refractiveIndexConstants"] 
        self.name           = "PMMA a.k.a. acrylic"
        if coeffs is None:
            # Add coefficients of BK7 crown glass
            self.source  = ("Sultanova, N.; Kasarova, S. & Nikolov, I. " +
                            "Dispersion properties of optical polymers " +
                            "Acta Physica Polonica, A, 2009, 116, 585-587")
            coeffs = np.array([ 2.3999964,
                               -8.308636e-2, 
                               -1.919562e-1,
                                8.720608e-2,
                               -1.666411e-2,
                                1.169519e-3])
        self.refractiveIndexConstants = coeffs
        
    def refractiveIndex(self,wavelength):   
        wavelength = wavelength*1e6 
        return np.sqrt(self.refractiveIndexConstants[0] +
                       self.refractiveIndexConstants[1]*(wavelength**2) +
                       self.refractiveIndexConstants[2]*(wavelength**-2) +
                       self.refractiveIndexConstants[3]*(wavelength**-4) +
                       self.refractiveIndexConstants[4]*(wavelength**-6) +
                       self.refractiveIndexConstants[5]*(wavelength**-8))


if __name__ == "__main__":
    # Library round-trip checks. Run with: python -m pyvsim.Library
    import tempfile
    from . import Core, Toolbox

    bk7  = "Schott N-BK7 Borosilicate Crown Glass"
    pmma = "PMMA a.k.a. acrylic"
    wl   = np.array([400e-9, 532e-9, 700e-9])
    assert bk7 in Glass().listDB()
    assert Plastic().listDB() == [pmma]

    for cls, name in [(Glass, bk7), (Plastic, pmma)]:
        m = cls()
        m.refractiveIndexConstants = m.refractiveIndexConstants * 0
        m.fetchFromDB(name)
        assert isinstance(m.refractiveIndexConstants, np.ndarray)
        assert np.allclose(m.refractiveIndex(wl), cls().refractiveIndex(wl))

    # Loading a lens restores its pupils and recomputes the pinhole positions
    ref  = Toolbox.Lens()
    lens = Toolbox.Lens()
    lens._E_scalar = 0
    lens._calculatePositions()
    lens.fetchFromDB("Generic 100mm")
    assert np.isclose(lens.E_scalar, ref.E_scalar)
    assert np.allclose(lens.PinholeFore, ref.PinholeFore)

    try:
        Glass().fetchFromDB("no such glass")
        raise AssertionError("missing entry must raise KeyError")
    except KeyError:
        pass

    # Contributing writes the file and refuses silent overwrites
    with tempfile.TemporaryDirectory() as tmp:
        Core.LIBRARY_DIR = tmp
        g = Glass(np.array([[1.0, 0.01]]))
        g.name = "Test glass"
        g.contributeToDB()
        try:
            g.contributeToDB()
            raise AssertionError("duplicate entry must raise ValueError")
        except ValueError:
            pass
        g.refractiveIndexConstants = np.array([[1.5, 0.01]])
        g.contributeToDB(overwrite = True)
        h = Glass()
        h.fetchFromDB("Test glass")
        assert np.allclose(h.refractiveIndexConstants, [[1.5, 0.01]])
        assert h.listDB() == ["Test glass"]

    print("Library module is running ok")
