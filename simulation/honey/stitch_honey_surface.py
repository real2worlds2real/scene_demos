"""Reconstruct one display surface through the ladle and its metered outlet.

The reservoir has an approximate gravity-oriented free surface and a wetted
channel leading to the source. Downstream particle coordinates are the retained
Newton result. Only the inlet-side visualization is reconstructed.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from geometry import DISH_TOP, ladle_mesh
from viscous_spoon import SpoonFilm

ROOT = Path(__file__).resolve().parent
import warp as wp
from newton.geometry import ParticleSurface

SPACING = .00085
LIP = np.array([.0416,0,.0050])
SEGMENTS = 96

def cavity_samples(width, lip_raise):
    vertices,_ = ladle_mesh(SEGMENTS, width=width, raise_lip=lip_raise)
    vertices = np.array(vertices)
    ring = vertices[1+7*SEGMENTS:1+8*SEGMENTS]
    inner = vertices[1+7*SEGMENTS:]
    floor = LinearNDInterpolator(inner[:,:2],inner[:,2])
    nearest_floor = NearestNDInterpolator(inner[:,:2],inner[:,2])
    # Interpolate the open rim in its actual plane coordinates to keep the
    # reservoir inside the spoon wall, including around its lowered pouring lip.
    rim_points = np.vstack((ring[:,:2],np.array([[0.,0.]])))
    rim_level = np.r_[ring[:,2],.030]
    roof = LinearNDInterpolator(rim_points,rim_level)
    dims = [np.arange(-.029,.041,SPACING),np.arange(-.025,.025,SPACING),np.arange(.0005,.031,SPACING)]
    pts = np.stack(np.meshgrid(*dims,indexing='ij'),-1).reshape(-1,3)
    bottom = floor(pts[:,:2])
    top = roof(pts[:,:2])
    inside = (pts[:,2]>bottom+.00045)&(pts[:,2]<top-.0010)
    return pts[inside], floor, nearest_floor

def free_surface(remaining, gravity_z, samples, particle_count):
    # Use remaining mass of the prescribed inlet. The cutoff is a simplified
    # hydrostatic surface clipped against the measured spoon's inner shell.
    target = min(len(samples),round(particle_count*remaining))
    if target<=0:
        return samples[:0]
    height = samples @ gravity_z
    selected = np.argpartition(height,target-1)[:target]
    return samples[selected]

def ease(progress):
    progress = np.clip(progress, 0., 1.)
    return progress**2 * (3-2*progress)


def channel_points(fill, floor, nearest_floor, flow, ramp, advance=1., from_pool=False):
    approximate = np.array([.0385,0,.0067])
    if len(fill):
        # Start inside the actual pool on the forward side, then run along the
        # concave channel rather than pointing a tube through the bowl wall.
        core=fill[(abs(fill[:,1])<.005)&(fill[:,0]>.004)]
        if len(core):
            start=max(.004,min(.018,float(np.quantile(core[:,0],.20))))
        else:
            start=.010
    else:
        start=.026
    near = flow[(flow[:,0]>.038)&(flow[:,0]<.049)&(abs(flow[:,1])<.006)&(flow[:,2]>-.0005)&(flow[:,2]<.011)]
    if len(near):
        outlet = near[np.argmin(np.linalg.norm(near-LIP,axis=1))]
    else:
        outlet = LIP
    # Smoothly follow the inside of the lip, then cross the actual exit to the
    # first retained downstream samples. Keep the bridge confined to the lip.
    if advance < 1:
        origin = start if from_pool else .026
        end_x = origin+(LIP[0]-origin)*advance
    else:
        end_x = max(LIP[0],float(outlet[0])+.0004)
    if end_x-start < SPACING:
        return np.empty((0,3))
    xs=np.arange(start,end_x+SPACING*.5,SPACING*.62)
    samples=[]
    for x in xs:
        travel=(x-start)/(end_x-start)
        half_width=(.0058*(1-travel)+.0028*travel) * np.clip(ramp,.20,1.)
        inside = x <= approximate[0]
        target_offset = 0 if inside else ((x-approximate[0])/(end_x-approximate[0]))*outlet[1]
        ys=np.arange(-half_width,half_width+SPACING*.6,SPACING*.68)+target_offset
        for y in ys:
            if inside:
                bottom = floor([x,y]).item()
                if not np.isfinite(bottom):
                    bottom = nearest_floor([min(x,.037),y]).item()
                valley = bottom+.00063
                thickness=(.0014+.0008*travel)*np.clip(ramp,.24,1.)
                cap = valley + thickness * (0.6+0.4*max(0.,1-(y/half_width)**2))
                for z in np.linspace(valley,cap,3):
                    samples.append((x,y,z))
            else:
                u=np.clip((x-approximate[0])/(end_x-approximate[0]),0,1)
                center=approximate[2]*(1-u)+outlet[2]*u
                for z in np.linspace(center-.0010,center+.0010,4):
                    if ((y-target_offset)/half_width)**2 + ((z-center)/.0017)**2<1.12:
                        samples.append((x,y,z))
    return np.asarray(samples).reshape(-1,3)


def pendant_points(down, growth, blend, span, flow):
    """Sample the first bead as its weight stretches the film over the rim."""
    side = np.array([0., 1., 0.])
    side -= down * (side @ down)
    side /= np.linalg.norm(side)
    normal = np.cross(down, side)
    length = .001 + max(0., span-.001)*growth
    tip = LIP + np.array([.00025, 0., .0005])
    pitch = SPACING*.46
    relative = flow-tip
    depth = relative @ down
    transverse_offset = relative - depth[:,None]*down
    within_neck = (depth > 0) & (np.linalg.norm(transverse_offset,axis=1)<.004)
    depth, transverse_offset = depth[within_neck], transverse_offset[within_neck]
    points = []
    for travel in np.linspace(0., 1., max(3, round(length/pitch)+1)):
        axial = length*travel
        alignment = np.exp(-((depth-axial)/.0024)**2)
        shift = (alignment @ transverse_offset)/(3.+alignment.sum())
        center = tip+down*axial+ease(travel/.3)*shift
        width = (.00045+.0007*growth)*(1.-.60*travel+.24*np.sin(np.pi*travel)**2)*blend
        if travel > .80:
            width *= np.sqrt(max(.09,(1.-travel)/.20))
        transverse = np.arange(-int(width/pitch), int(width/pitch)+1)*pitch
        for a in transverse:
            for b in transverse:
                if a*a+b*b <= width*width:
                    points.append(center + a*side + b*normal)
    return np.asarray(points).reshape(-1,3)


def draining_wall(floor, time_from_last_packet, coverage=1.):
    """Leave a narrowing streak inside the preceding pool's footprint."""
    coated = ease((time_from_last_packet+.75)/.37)
    thinning = 1.-ease((time_from_last_packet+.25)/.61)
    maximum_depth = .0028*coated*thinning*coverage
    if maximum_depth < .00032:
        return np.empty((0,3))
    travel = ease((time_from_last_packet+.40)/.63)
    center_x = .0295+.0047*travel
    center_y = -.0007
    half_length = .0086-.0032*travel
    half_width = .0031-.0016*travel
    pitch = SPACING*.56
    xy = np.stack(np.meshgrid(np.arange(.019,.0395,pitch),
                              np.arange(-.004,.003,pitch),indexing='ij'),axis=-1).reshape(-1,2)
    weight = 1.-((xy[:,0]-center_x)/half_length)**2-((xy[:,1]-center_y)/half_width)**2
    wall_z = floor(xy)
    good = (weight>0.)&np.isfinite(wall_z)
    xy,wall_z = xy[good],wall_z[good]
    depth = maximum_depth*weight[good]**.78
    points = []
    for portion in (.20,.60,1.):
        shown = depth>max(.00024,portion*.00062)
        points.append(np.column_stack((xy[shown],wall_z[shown]+.00053+portion*depth[shown])))
    return np.concatenate(points)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('reservoir',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frames',default='0-161')
    parser.add_argument('--opening-reference',type=Path,
                        help='Keep the reviewed visible fill when replacing just the discharge tail.')
    parser.add_argument('--film-viscosity',type=float,
                        help='Use a time-dependent viscous layer in the ladle during the opening.')
    parser.add_argument('--drain-lag',type=float,default=0.,
                        help='Response time in seconds of the coating left inside the ladle.')
    parser.add_argument('--interior-delay',type=float,default=0.,
                        help='Additional visual lag for the final wetted trace inside the ladle.')
    parser.add_argument('--finish-interior',nargs=2,type=float,metavar=('START','CLEAR'),
                        help='Taper the visible residue between these shot times.')
    args=parser.parse_args()
    if args.interior_delay and not args.drain_lag:
        parser.error('--interior-delay requires --drain-lag')
    args.output.mkdir(parents=True,exist_ok=False)
    report=json.loads((args.source/'report.json').read_text())
    count=report['total_particles']
    opening_count = (json.loads(args.opening_reference.read_text())['total_particles']
                     if args.opening_reference else count)
    cavity,floor,nearest_floor=cavity_samples(report['spout_width'],report['raise_lip'])
    wp.init()
    wp.set_device('cuda:0')
    surface=ParticleSurface(
        voxel_size=SPACING*.55,kernel_radius=SPACING*3.8,threshold=.235,
        anisotropic=True,anisotropy_ratio=8.0,anisotropy_min_neighbors=8,
        anisotropy_scale=1.4,kernel_scale=.6,field_smooth_iterations=1,
        mesh_smooth_iterations=2,device='cuda:0')
    nums=[]
    for part in args.frames.split(','):
        lo,_,hi=part.partition('-')
        nums.extend(range(int(lo),int(hi or lo)+1))
    mass_counts=np.array([f['emitted'] for f in report['frames']])
    wetting=np.clip(gaussian_filter1d(np.maximum(np.diff(mass_counts,prepend=0),0).astype(float),2.0)/150,0,1)
    inlet = report.get('inlet', {})
    slow_start = inlet.get('startup_s', 0.) > 0
    slow_stop = inlet.get('shutdown_s', 0.) > 0
    first_packet = inlet.get('first_packet_s', 2.)
    last_packet = inlet.get('last_packet_s', 4.82)
    taper_start = inlet.get('end_s', 4.82) - inlet.get('shutdown_s', 0.)
    fps = report['fps']
    if args.drain_lag:
        sample_t = np.arange(len(mass_counts))/fps
        supply = opening_count + (count-opening_count)*ease((sample_t-taper_start)/.33)
        quota = np.maximum(0.,1.-mass_counts/supply)
        drainage = quota.copy()
        mix = 1.-np.exp(-1./(fps*args.drain_lag))
        for i in np.flatnonzero(sample_t > taper_start-.11):
            drainage[i] = drainage[i-1]+mix*(quota[i]-drainage[i-1])
        displayed_quota = .24*quota + .76*drainage
        with np.load(args.source/f'{round(taper_start*fps):04}.npz') as reference:
            contact_up = Rotation.from_quat(reference['rotation']).as_matrix()[2]
    with np.load(args.reservoir/'0060.npz') as current:
        q=Rotation.from_quat(current['rotation'])
        original_local=q.inv().apply(current['particles']-current['cup'])
    # Match the initial observed volume before drawing the thin film.
    cavity_count = len(original_local)
    original_order = np.lexsort((original_local[:,2], original_local[:,1], original_local[:,0]))
    spoon = None
    if args.film_viscosity is not None:
        spoon = SpoonFilm(report,SPACING,cavity_count*SPACING**3,args.film_viscosity)
        height_fields = spoon.run(args.source,max(nums),np.maximum(0.,1.-mass_counts/opening_count))
    log=[]
    for i in nums:
        with np.load(args.source/f'{i:04}.npz') as data:
            points=data['particles'].copy()
            position=data['cup'].copy()
            orientation=data['rotation'].copy()
            remaining=float(data['remaining_fraction'])
            recorded_v=data['vertices'].copy()
            recorded_f=data['triangles'].copy()
        rot=Rotation.from_quat(orientation)
        seconds = i/fps
        mouth=wetting[i]
        tapering = slow_stop and seconds >= taper_start
        if opening_count != count:
            adjustment = ease((seconds-taper_start)/.33)
            supply = (1.-adjustment)*opening_count+adjustment*count
            remaining = max(0., 1.-len(points)/supply)
        display_remaining = remaining
        coating_time = seconds
        coverage = 1.
        if args.finish_interior:
            start, clear = args.finish_interior
            coverage = 1.-ease((seconds-start)/(clear-start))
        upward = rot.as_matrix()[2]
        if args.drain_lag and seconds > taper_start-.11:
            # The mobile pool drains first. A small portion of the remaining
            # stock follows the slower response of the coating on the steel.
            display_remaining = .24*remaining + .76*drainage[i]
            sticking = .72*ease((seconds-last_packet+.04)/.28)
            upward = (1.-sticking)*upward + sticking*contact_up
            coating_time -= args.interior_delay*ease((seconds-last_packet+.45)/.66)
        residue = (ease((seconds-last_packet+.16)/.16) *
                   (1.-ease((seconds-last_packet-.13)/.31))) if tapering else 0.
        if i <= 60 and spoon is None:
            with np.load(args.reservoir/f'{i:04}.npz') as fill:
                vertices=fill['vertices'].copy()
                triangles=fill['triangles'].copy()
            params={'interior_count':cavity_count,'film_count':0}
        elif display_remaining>.001 or mouth>.15 or residue>.25:
            takeover = ease((seconds-1.32)/2.50)
            if spoon is not None and takeover < 1.:
                heights = height_fields[i]
                steady = spoon.equilibrium(upward,spoon.volume*remaining)
                stock = spoon.samples(spoon.stretch_toward_outlet(heights,steady,takeover))
            else:
                stock=free_surface(display_remaining,upward,cavity,cavity_count)
            if args.interior_delay and coating_time < seconds:
                interior_volume = np.interp(coating_time,sample_t,displayed_quota)
                interior_stock = free_surface(coverage*interior_volume,upward,cavity,cavity_count)
            else:
                interior_stock = stock
            stock_transition_end = first_packet+.28 if slow_start else 70/fps
            if spoon is None and seconds < stock_transition_end and len(stock):
                # Move the reservoir forward together as the pour starts.
                # Pair samples by their longitudinal position in the spoon.
                stock_order = np.lexsort((stock[:,2], stock[:,1], stock[:,0]))
                original_indices = np.rint(np.linspace(0, cavity_count-1, len(stock))).astype(int)
                fraction = ease((seconds-60/fps)/(stock_transition_end-60/fps))
                stock = (1-fraction)*original_local[original_order[original_indices]] + fraction*stock[stock_order]
                interior_stock = stock
            stream_local=rot.inv().apply(points-position)
            film = np.empty((0,3))
            coating_flow = np.interp(coating_time*fps,np.arange(len(wetting)),wetting) if args.interior_delay else mouth
            coating_flow *= coverage
            if slow_start and seconds < first_packet+.58:
                travel_start = 1.35 if spoon is not None else 60/fps
                advance = ease((seconds-travel_start)/(first_packet-.04-travel_start))
                wet_film = max(mouth, .37*(advance if spoon is not None else ease((seconds-60/fps)/.34)))
                if advance > 0:
                    film = channel_points(stock,floor,nearest_floor,stream_local,wet_film,
                                          advance,from_pool=spoon is not None)
                growth = ease((seconds-(first_packet-.11))/.53)
                blend = 1.-ease((seconds-(first_packet+.41))/.17)
                if growth > 0 and blend > .25:
                    down = rot.inv().apply([0., 0., -1.])
                    span = max(.002, (position+rot.apply(LIP))[2]-DISH_TOP-.0018)
                    bead = pendant_points(down,growth,blend,span,stream_local)
                    film = np.concatenate((film,bead))
            elif coating_flow>(.018 if tapering else .15) and (not tapering or coating_time<last_packet+.035):
                film = channel_points(interior_stock,floor,nearest_floor,stream_local,coating_flow)
            if args.drain_lag and tapering:
                wet_wall = draining_wall(floor,coating_time-last_packet,coverage)
                film = np.concatenate((film,wet_wall))
            if residue > .25:
                # Let a small remnant stay attached to the lip after the strand
                # breaks. The last Newton particles still fall into the dish.
                down = rot.inv().apply([0., 0., -1.])
                bead = pendant_points(down,.55,residue,.001+.0024*residue,stream_local)
                film = np.concatenate((film,bead))
            positions=np.concatenate((points,rot.apply(interior_stock)+position,rot.apply(film)+position))
            _,unique=np.unique(np.floor(positions/(SPACING*.62)).astype(np.int32),axis=0,return_index=True)
            positions=positions[np.sort(unique)]
            mesh=surface.extract(wp.array(positions,dtype=wp.vec3),
                                 wp.full(len(positions),SPACING*.5,dtype=wp.float32))
            v,f,_=mesh.to_arrays()
            vertices=v.numpy()
            triangles=f.numpy().reshape(-1,3)
            params={'interior_count':len(stock),'film_count':len(film)}
            if len(stock):
                params['pool_x_mm'] = float(stock[:,0].mean()*1000)
        else:
            vertices,triangles=recorded_v,recorded_f
            params={'interior_count':0,'film_count':0}
        np.savez_compressed(args.output/f'{i:04}.npz',vertices=vertices,triangles=triangles,
                            particles=points,cup=position,rotation=orientation,
                            remaining_fraction=remaining)
        log.append({'frame':i,'upstream_visual':params})
        if i%10==0:
            print(i,params, len(triangles),flush=True)
    report.update(display_surface='Single surface; inlet-side film and inventory reconstruction, retained Newton downstream',
                  display_frames=log)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    main()
