import numpy as np

nx = 501
nz = 201

dx = 10.0
dz = 10.0

vp = np.array([1500, 1800, 2000])
vs = np.array([   0, 1060, 1180])
ro = np.array([1000, 2400, 2450])
z = np.array([750, 1000])

# Acquisition Goemetry

ns = 1
nr = 100

SPS = np.zeros((ns, 2))
RPS = np.zeros((nr, 2))

SPS[:,0] = 2500.0
SPS[:,1] = 100.0 

RPS[:,0] = np.linspace(25, 4975, nr)
RPS[:,1] = 10.0 

np.savetxt("../inputs/geometry/test_SPS.txt", SPS, fmt = "%.2f", delimiter = ",")
np.savetxt("../inputs/geometry/test_RPS.txt", RPS, fmt = "%.2f", delimiter = ",")

Vp = np.zeros((nz, nx))
Vs = np.zeros((nz, nx))
Ro = np.zeros((nz, nx))

for i in range(len(vp)):
    
    layer = int(np.sum(z[:i])/dz)

    Vp[layer:] = vp[i]
    Vs[layer:] = vs[i]
    Ro[layer:] = ro[i]

Vp.flatten("F").astype(np.float32, order = "F").tofile("../inputs/models/test_vp.bin")
Vs.flatten("F").astype(np.float32, order = "F").tofile("../inputs/models/test_vs.bin")
Ro.flatten("F").astype(np.float32, order = "F").tofile("../inputs/models/test_ro.bin")
