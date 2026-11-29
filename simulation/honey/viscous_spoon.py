"""An overdamped thin-film model for the ladle's opening shot."""
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from geometry import ladle_mesh


class SpoonFilm:
    def __init__(self, report, spacing, volume, viscosity):
        self.spacing = spacing
        self.volume = volume
        self.mobility = 1400. * 9.81 / (3. * viscosity)
        segments = 96
        vertices, _ = ladle_mesh(segments, width=report['spout_width'],
                                 raise_lip=report['raise_lip'])
        vertices = np.asarray(vertices)
        inner = vertices[1+7*segments:]
        rim = inner[:segments]
        x, y = np.meshgrid(np.arange(-.029,.0416,spacing),
                           np.arange(-.025,.025,spacing), indexing='ij')
        floor = LinearNDInterpolator(inner[:,:2],inner[:,2])(x,y) + .0005
        limit = LinearNDInterpolator(np.vstack((rim[:,:2], [0.,0.])),
                                    np.r_[rim[:,2],.030])(x,y) - .0007
        self.open = np.isfinite(floor+limit) & (floor<limit)
        self.floor = np.where(self.open,floor,0.)
        self.rim = np.where(self.open,limit,0.)
        self.x,self.y = x,y
        self.sink_weight = .12 + .88 * np.exp(-((x-.034)/.016)**2-(y/.020)**2)

    def equilibrium(self, up, volume):
        if volume <= 0.:
            return np.zeros_like(self.floor)
        up_z = max(.12, up[2])
        bed_head = self.floor*up_z + self.x*up[0] + self.y*up[1]
        available = self.rim-self.floor
        low,high = bed_head[self.open].min(), bed_head[self.open].max()+.04
        for _ in range(28):
            cutoff = (low+high)/2
            h = np.clip((cutoff-bed_head)/up_z,0.,available)
            if h.sum()*self.spacing**2 < volume:
                low = cutoff
            else:
                high = cutoff
        return h

    def redistribute(self, h, up, dt):
        head = ((self.floor+h)*up[2]+self.x*up[0]+self.y*up[1]
                + 3.*np.maximum(0., h+self.floor-self.rim))
        scale = self.mobility*dt/self.spacing**2
        for axis in (0,1):
            section = [slice(None)]*2
            section[axis] = slice(None,-1)
            a = tuple(section)
            section[axis] = slice(1,None)
            b = tuple(section)
            slope = head[a]-head[b]
            upstream = np.where(slope>=0.,h[a],h[b])
            conductance = scale*upstream**3
            flux = slope*conductance/(1.+4.*conductance*max(.25,up[2]))
            flux *= self.open[a]&self.open[b]
            flux = np.clip(flux,-.20*h[b],.20*h[a])
            h[a] -= flux
            h[b] += flux

    def samples(self, h):
        # Sample each wet column up to its continuously changing height. Use a
        # top row at the true surface to avoid snapping between voxel layers.
        h = np.minimum(h,self.rim-self.floor)
        active = h > .00058
        x,y,floor,depth = self.x[active],self.y[active],self.floor[active],h[active]
        layers = np.maximum(1,np.ceil(depth/self.spacing).astype(int))
        result = []
        for layer in range(layers.max(initial=0)):
            shown = layers > layer
            z = floor[shown] + depth[shown]*(layer+.55)/layers[shown]
            result.append(np.column_stack((x[shown],y[shown],z)))
        return np.concatenate(result) if result else np.empty((0,3))

    def stretch_toward_outlet(self, h, target, progress):
        """Move equal-volume bands, with the front stretching ahead of the tail."""
        if progress <= 0.:
            return h
        rows = np.arange(h.shape[0])
        quantile = (np.arange(480)+.5)/480.

        def cross_sections(field):
            row_volume = field.sum(axis=1)
            cdf = np.cumsum(row_volume)/row_volume.sum()
            occupied = row_volume>0.
            centers = cdf[occupied]-.5*row_volume[occupied]/row_volume.sum()
            indices = np.interp(quantile,centers,rows[occupied])
            base = np.floor(indices).astype(int)
            after = np.minimum(base+1, len(rows)-1)
            profile = field[base]*(1.-indices[:,None]+base[:,None])
            profile += field[after]*(indices[:,None]-base[:,None])
            profile /= profile.sum(axis=1,keepdims=True)
            return indices,profile

        start, profile_start = cross_sections(h)
        end, profile_end = cross_sections(target)
        stretch = progress**(1.54-.94*quantile)
        dest = start+(end-start)*stretch
        profile = (1.-stretch[:,None])*profile_start+stretch[:,None]*profile_end
        depth = np.zeros_like(h)
        row = np.floor(dest).astype(int)
        weight = dest-row
        unit_mass = h.sum()/len(quantile)
        np.add.at(depth,row,unit_mass*(1.-weight[:,None])*profile)
        np.add.at(depth,np.minimum(row+1,len(rows)-1),unit_mass*weight[:,None]*profile)
        depth = gaussian_filter1d(depth,.57,axis=0,mode='nearest')
        return np.where(self.open,depth,0.)

    def run(self, source, end_frame, fractions):
        fps = 30
        orientations = []
        for i in range(end_frame+1):
            with np.load(Path(source)/f'{i:04}.npz') as frame:
                orientations.append(frame['rotation'])
        clock = np.arange(end_frame+1)/fps
        motion = Slerp(clock,Rotation.from_quat(orientations))
        substeps = 32
        dt = 1/(substeps*fps)
        pose_samples = motion(np.arange(end_frame*substeps+1)*dt).as_matrix()
        up_vectors = pose_samples[:,2,:]
        h = self.equilibrium(up_vectors[0],self.volume)
        surfaces = {}
        for i in range(end_frame+1):
            if i:
                previous = fractions[i-1]
                for k in range(1,substeps+1):
                    up = up_vectors[(i-1)*substeps+k]
                    self.redistribute(h,up,dt)
                    target = self.volume*(previous+(fractions[i]-previous)*k/substeps)
                    target /= self.spacing**2
                    loss = max(0.,h.sum()-target)
                    if loss:
                        weighted = h*self.sink_weight
                        h -= np.minimum(h,weighted*(loss/weighted.sum()))
            surfaces[i] = h.copy()
        return surfaces
