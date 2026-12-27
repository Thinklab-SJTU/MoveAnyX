"""Normalize mesh winding while retaining every original material triangle."""
import numpy as np
from collections import defaultdict,deque

def orient_mesh(vertices,faces):
    # Shared topology for tiny duplicate seams, retaining the same coordinates.
    _, first, inverse=np.unique(np.round(vertices,7),axis=0,return_index=True,return_inverse=True)
    v=vertices[first]
    f=inverse[faces].copy()
    edges=defaultdict(list)
    for i,row in enumerate(f):
        for a,b in zip(row,np.roll(row,-1)):
            edges[tuple(sorted((int(a),int(b))))].append((i,int(a)<int(b)))
    graph=defaultdict(list)
    for adjacent in edges.values():
        if len(adjacent)==2:
            (a,i),(b,j)=adjacent
            graph[a].append((b,i==j));graph[b].append((a,i==j))
    parity={}
    components=[]
    for i in range(len(f)):
        if i in parity:continue
        queue=deque([i]);parity[i]=False;component=[]
        while queue:
            a=queue.popleft();component.append(a)
            for b,flip in graph[a]:
                if b not in parity:parity[b]=parity[a]^flip;queue.append(b)
        components.append(component)
    flips=np.array([parity[i] for i in range(len(f))])
    f[flips]=f[flips][:,[0,2,1]]
    for group in components:
        tri=v[f[group]]
        centre=tri.mean((0,1))
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        outward=np.sum(cross*(tri.mean(1)-centre))
        # Positive signed volume gives outward faces for a closed component.
        if outward < -1e-10:f[group]=f[group][:,[0,2,1]]
    return v,f,dict(original_vertices=len(vertices),welded_vertices=len(v),
                    triangles=len(f),component_count=len(components),
                    reversed_faces=int(np.sum(np.any(f!=inverse[faces],axis=1))))

def prepare_geometry(source, output, axis_assignment=(0,1,2)):
    """Create an outward-facing task mesh in the current run directory."""
    import hashlib
    from pathlib import Path
    from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh, Y_TO_Z

    source=Path(source).resolve(strict=True)
    output=Path(output)
    vertices,faces=read_object_mesh(source)
    vertices,faces,receipt=orient_mesh(vertices,faces)
    assignment=tuple(axis_assignment)
    if sorted(assignment)!=[0,1,2]:
        raise ValueError("Expected an XYZ permutation")
    if np.linalg.det(np.eye(3)[:,assignment])<0.:
        # The shared replay applies the axis permutation after this stage.
        # A reflection requires reversing triangle orientation once more.
        faces=faces[:,[0,2,1]]
    receipt["axis_assignment"]=list(assignment)
    with output.open("x",encoding="ascii") as stream:
        for x,y,z in (vertices@Y_TO_Z)*100.:
            stream.write(f"v {x:.10f} {y:.10f} {z:.10f}\n")
        for a,b,c in faces:
            stream.write(f"f {a+1} {b+1} {c+1}\n")
    receipt.update(input=str(source),output=str(output),
                   input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    return output,receipt
