# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Besiege 71/72/73 几何复算。NumPy 2，位置均以机器局部坐标输入。"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np

f = np.float32
xyz = lambda a: np.asarray(a, dtype=f)


def unit(v):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, size, out=np.zeros_like(v), where=size > f(1e-5))


def rotate(q, p):
    x, y, z, w = q
    mat = xyz([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
               [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
               [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return p @ mat.T


def lerp(a, b, t):
    return a + (b-a)*np.clip(t, 0, 1)


class Edge:
    """start/end 为边块自身顺序。raw(t) 沿存档方向，调用对象沿面环方向。"""
    def __init__(self, start, mid, end, reverse=False):
        self.reverse = reverse
        if reverse:
            start, end = end, start
        a, b, m = map(xyz, (start, end, mid))
        self.a, self.b, self.m = a, b, m
        self.delta = b-a
        diff = m-(a+self.delta*f(.5))
        self.straight = np.dot(diff, diff) < f(.0001)
        self.angle = f(0)
        if self.straight:
            self.length = np.linalg.norm(self.delta)
            return
        r, s = a-m, b-m
        lr, ls = np.linalg.norm(r), np.linalg.norm(s)
        if min(lr, ls) == 0:
            raise ValueError('曲边的中间点与端点重合')
        self.length = lr+ls
        x, y = -s/ls, r/lr
        dot = np.dot(x, y)
        with np.errstate(invalid='ignore'):
            self.angle = f(57.29578)*np.clip(np.arccos(dot), -1, 1)
        if abs(self.angle) > 45:
            dot = f(np.cos(np.pi/4))
        q = unit(xyz([*np.cross(x, y), 1+dot]))
        self.path = xyz([a+rotate(q, r), a, m, b, b+rotate(q*xyz([-1,-1,-1,1]), s)])

    def raw(self, t):
        t = xyz(t)
        if np.any((t < 0) | (t > 1)):
            raise ValueError('边参数超出 [0,1]')
        if self.straight:
            return self.a+self.delta*t[..., None]
        k = np.minimum((2*t).astype(int), 1)
        u = (2*t-k.astype(f))[..., None]
        a, b, c, d = (self.path[k+i] for i in range(4))
        return f(.5)*((-a+3*b-3*c+d)*(u*u*u) + (2*a-5*b+4*c-d)*(u*u) + (c-a)*u + 2*b)

    def __call__(self, t):
        return self.raw(1-xyz(t) if self.reverse else t)


@dataclass
class Spec:
    nodes: object
    mids: object
    mask: int = 0
    pos: tuple = (0,0,0)
    rot: tuple = (0,0,0,1)
    scale: tuple = (1,1,1)
    version: int = 2
    thickness: float = .08


class Surface:
    def __init__(self, spec):
        self.spec = spec
        p, m = xyz(spec.nodes), xyz(spec.mids)
        n = len(p)
        if n not in (3, 4) or p.shape != (n,3) or p.shape != m.shape:
            raise ValueError('需要按环序排列的三或四个角点与对应边点')
        self.quad = n == 4
        self.edges = [Edge(p[i], m[i], p[(i+1)%n], bool(spec.mask & (1<<i))) for i in range(n)]
        self.straight = all(e.straight for e in self.edges)
        self.origin = xyz(spec.pos)
        self.linear = rotate(xyz(spec.rot), np.diag(xyz(spec.scale))).T
        self.inv = np.linalg.inv(self.linear)
        self.shift = -(self.inv @ self.origin)
        self.nodes = self.local(p)
        self.h = np.clip(f(spec.thickness), f(.005), f(10 if spec.version >= 2 else .12))
        self.width, self.height = self._size()

    def local(self, p):
        return xyz(p) @ self.inv.T + self.shift

    def machine(self, p):
        return xyz(p) @ self.linear.T + self.origin

    def _size(self):
        e = self.edges
        def div(length):
            return int(np.clip(np.ceil(f(1.5)*length), 5, 11))
        w = div(max(e[0].length, e[2].length))
        if not self.quad:
            if self.straight and min(e[0].length, e[2].length) < f(1.04):
                return 1, 1
            return w, div(e[1].length)
        h = div(max(e[1].length, e[3].length))
        a,b,c,d = self.nodes
        def right(x, y):
            angle = f(57.29578)*np.arccos(np.clip(unit(x) @ unit(y), -1, 1))
            return abs(angle-90) < 10
        def offset(i):
            return e[i].m - (e[i].a + e[i].delta*f(.5))
        def similar(i, j):
            return abs(e[i].angle-e[j].angle) < 50 and offset(i) @ offset(j) > 0
        if right(b-a, d-a) and right(b-c, d-c):
            if self.straight:
                return 1, 1
            if e[0].straight and e[2].straight and similar(3,1):
                return 1,h
            if e[1].straight and e[3].straight and similar(2,0):
                return w,1
        return w,h

    def point(self, u, v, local=False):
        """标量或可广播数组。先在 73 局部坐标内求中面。"""
        u, v = np.broadcast_arrays(xyz(u), xyz(v))
        if np.any((u<0)|(u>1)|(v<0)|(v>1)):
            raise ValueError('面参数超出 [0,1]')
        U, V = u[...,None], v[...,None]
        def edge(i, t):
            return self.local(self.edges[i](t))
        a,b,c = self.nodes[:3]
        if self.quad:
            p = lerp(lerp(a,b,U), lerp(self.nodes[3],c,U), V)
            if not self.straight:
                p = lerp(edge(0,u),edge(2,1-u),V) + lerp(edge(3,1-v),edge(1,v),U) - p
        else:
            p = lerp(a,lerp(b,c,U),V)
            if not self.straight:
                p = lerp(a,edge(1,u),V) + lerp(edge(0,v),edge(2,1-v),U) - p
        return p if local else self.machine(p)

    def grid(self):
        """返回局部中面点和用于加厚的法线。按 [行 v, 列 u, xyz] 排列。"""
        w,h = self.width,self.height
        u,v = np.meshgrid(np.arange(w+1,dtype=f)*(f(1)/w),np.arange(h+1,dtype=f)*(f(1)/h))
        p = self.point(u,v,True)
        u[:,-1] -= f(.06)
        v[-1,:] -= f(.06)
        if self.quad:
            u[[0,-1],0] = f(.06)
            v[0,[0,-1]] = f(.06)
        else:
            v[0,:] = f(.06)
        center = self.point(u,v,True)
        dv = self.point(u,v+f(.05),True)-center
        du = self.point(u+f(.05),v,True)-center
        return p,unit(np.cross(dv,du))

    def mesh(self, local=False):
        """返回位置、三角形索引。焊接侧壁与正反面的同位置顶点，省略 UV 与零填充。"""
        if np.isnan(self.h):
            return np.empty((0,3),f),np.empty((0,3),int)
        p,n = self.grid()
        verts = np.vstack([(p+self.h*n).reshape(-1,3), (p-self.h*n).reshape(-1,3)])
        size = len(verts)//2
        ids = np.arange(size).reshape(p.shape[:2])
        faces = []
        for j in range(self.height):
            for i in range(self.width):
                a,b,c,d = ids[j:j+2,i:i+2].ravel()
                faces.extend([(a,c,b),(b,c,d),(size+a,size+b,size+c),(size+b,size+d,size+c)])
        sides = [ids[:,-1],ids[-1,::-1],ids[::-1,0]]
        if self.quad:
            sides.insert(0,ids[0,:])
        for side in sides:
            for a,b in zip(side,side[1:]):
                faces.extend([(a,b,size+a),(size+a,b,size+b)])
        return (verts if local else self.machine(verts)),np.asarray(faces)


def read_bsg(path):
    """依次生成 (ID73 GUID, Spec)，处理 edges 和旧 nodes 格式。"""
    blocks = {b.get('guid').lower():b for b in ET.parse(path).iter('Block')}
    def vec(b, name='Position'):
        obj = b.find('Transform/'+name)
        return tuple(float(obj.get(k)) for k in ('xyzw' if name=='Rotation' else 'xyz'))
    def data(b):
        return {item.get('key'):item.text for item in b.find('Data')}
    pairs, lookup = {}, {}
    for key,b in blocks.items():
        if b.get('id')=='72':
            item = data(b)
            pair = tuple(item[k].lower() for k in ('start','end'))
            pairs[key] = pair
            lookup.setdefault(frozenset(pair),key)
    for key,b in blocks.items():
        if b.get('id')!='73':
            continue
        item = data(b)
        if 'nodes' in item:
            order = item['nodes'].lower().split('|')
            ring = [lookup[frozenset((a,c))] for a,c in zip(order,order[1:]+order[:1])]
        else:
            ring = item['edges'].lower().split('|')
        order, mask = [],0
        for i,k in enumerate(ring):
            a,c = pairs[k]
            if c not in pairs[ring[(i+1)%len(ring)]]:
                a,c = c,a
                mask |= 1<<i
            order.append(a)
        for i,k in enumerate(ring):
            if set(pairs[k])!={order[i],order[(i+1)%len(order)]}:
                raise ValueError(f'{key} 的边环不闭合')
        yield key,Spec([vec(blocks[k]) for k in order],[vec(blocks[k]) for k in ring],
                       mask,vec(b),vec(b,'Rotation'),vec(b,'Scale'),
                       int(item.get('bmt-version',0)),float(item.get('bmt-thickness',.08)))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='按 Besiege 存档复算 ID73 中面及加厚网格')
    ap.add_argument('bsg')
    ap.add_argument('--obj',help='可选，导出机器局部坐标下的蒙皮三角网格')
    args = ap.parse_args()
    offset = 1
    out = open(args.obj,'x',encoding='utf8') if args.obj else None
    try:
        for key,spec in read_bsg(args.bsg):
            s = Surface(spec)
            print(key,len(s.edges),sum(not e.straight for e in s.edges),
                  f'{s.width}x{s.height}',*s.point(.5,.5))
            if out:
                vertices,faces = s.mesh()
                print('o',key,file=out)
                for p in vertices:
                    print('v',*p,file=out)
                for tri in faces:
                    print('f',*(tri+offset),file=out)
                offset += len(vertices)
    finally:
        if out:
            out.close()
