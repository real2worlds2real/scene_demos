"""Shared render and collision dimensions, in metres."""
DISH_CENTER = (.542, 0)
DISH_TOP = .012
# Outer cup floor, rear wall, sides, and a narrow lower opening in the front lip.
CUP_BOXES = [
    ((0, 0, -.003), (.058, .044, .006)),
    ((-.026, 0, .020), (.006, .044, .040)),
    ((0, -.019, .020), (.052, .006, .040)),
    ((0, .019, .020), (.052, .006, .040)),
    ((.026, -.014, .017), (.006, .016, .034)),
    ((.026, .014, .017), (.006, .016, .034)),
]

def ladle_mesh(segments=96, width=.43, raise_lip=0.):
    """Closed ceramic bowl with a drawn lip whose lowest point faces +X."""
    from math import cos, exp, pi, sin

    # radius in x/y, z, extension and lowering at the pouring lip
    profile = [
        (.008,.008,-.0032,0,0), (.016,.015,-.003,.001,0),
        (.022,.019,.001,.003,.001), (.026,.022,.009,.007,.010),
        (.029,.025,.024,.010,.024),
        (.0297,.0257,.029,.011,.027), (.0294,.0255,.031,.011,.028),
        (.0278,.0240,.0305,.010,.027),
        (.0260,.0223,.0278,.0095,.0245),
        (.0233,.0195,.0145,.006,.012),
        (.0190,.0160,.0060,.002,.004),
        (.0140,.0120,.0012,0,0), (.007,.007,.0001,0,0),
    ]
    vertices = [(0., 0., -.0032)]
    for rx, ry, z, extension, lower in profile:
        for i in range(segments):
            angle = 2*pi*i/segments
            snout = exp(-(min(angle,2*pi-angle)/width)**2)
            vertices.append(((rx+extension*snout)*cos(angle), ry*sin(angle),
                             z-(lower-max(0., z-.003)/.028*raise_lip)*snout))
    top = len(vertices)
    vertices.append((0.,0.,0.))
    faces = []
    for i in range(segments):
        nxt = (i+1)%segments
        faces.append((0,1+nxt,1+i))
        for row in range(len(profile)-1):
            low = 1+row*segments
            high = low+segments
            faces.extend([(low+i,low+nxt,high+nxt),(low+i,high+nxt,high+i)])
        last = 1+(len(profile)-1)*segments
        faces.append((last+i,last+nxt,top))
    return vertices, faces
