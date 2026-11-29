"""Exact rational cubic native-grid time proposal, never acceptance.

Each original scalar float is interpreted exactly as its binary rational.
Sturm isolation excludes certified root boxes; the returned interior cell has
all original p/v/a/j inequalities satisfied in real arithmetic. F32 rebuilding
and every original native gate remain mandatory and may reject the proposal.
"""
from fractions import Fraction as F
from functools import reduce
import math

def number(x,label):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):
        raise ValueError(label+' must be a finite numeric scalar')
    return F(x)

def vector(xs,length,label):
    if not isinstance(xs,(list,tuple)) or len(xs)!=length:
        raise ValueError(label+' dimension mismatch')
    return [number(x,label) for x in xs]

def trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return tuple(p)

def value(p, x):
    out = F(0)
    for c in reversed(p):
        out = out*x+c
    return out

def derivative(p):
    return trim([i*p[i] for i in range(1,len(p))] or [F(0)])

def remainder(a,b):
    a=list(a)
    while len(a)>=len(b) and any(a):
        c=a[-1]/b[-1];shift=len(a)-len(b)
        for i,x in enumerate(b):a[i+shift]-=c*x
        a=list(trim(a))
    return trim(a)

def sturm(p):
    seq=[trim(p),derivative(p)]
    if not any(seq[-1]):return seq[:1]
    while True:
        r=tuple(-x for x in remainder(seq[-2],seq[-1]))
        if not any(r):break
        seq.append(r)
    return seq

def variations(seq,x):
    signs=[1 if v>0 else -1 for p in seq if (v:=value(p,x))!=0]
    return sum(a!=b for a,b in zip(signs,signs[1:]))

def root_boxes(p,lo,hi,width=F(1,2**40)):
    if len(p)==1:return []
    seq=sturm(p);boxes=[]
    # Roots at original dt boundaries do not affect interior feasibility.
    def visit(a,b):
        count=variations(seq,a)-variations(seq,b)
        if count==0:return
        if b-a<=width:
            boxes.append((a,b));return
        mid=(a+b)/2
        if value(p,mid)==0:
            # Isolate exact midpoint roots in a small box whose endpoints are
            # not roots; remaining intervals then retain ordinary Sturm counts.
            eps=min(width/4,(b-a)/8)
            l,r=mid-eps,mid+eps
            while value(p,l)==0 or value(p,r)==0:eps/=2;l,r=mid-eps,mid+eps
            visit(a,l);boxes.append((l,r));visit(r,b)
        else:
            visit(a,mid);visit(mid,b)
    visit(lo,hi)
    return boxes

def primitive(p):
    p=trim(p);den=reduce(lambda a,b:a//math.gcd(a,b)*b,(x.denominator for x in p),1)
    ints=[int(x*den) for x in p];g=reduce(math.gcd,(abs(x) for x in ints)) or 1
    return tuple(F(x//g) for x in ints)

def feasible_cells(polynomials,lo,hi):
    """All certified open cells outside isolated root boxes; no sampling claim."""
    lo,hi=F(lo),F(hi)
    if not lo>0 or not hi>lo:raise ValueError('positive ordered original time bounds required')
    ps=list(dict.fromkeys(primitive(p) for p in polynomials))
    if any(len(p)==1 and p[0]>0 for p in ps):return []
    boxes=sorted(box for p in ps for box in root_boxes(p,lo,hi))
    merged=[]
    for a,b in boxes:
        a,b=max(a,lo),min(b,hi)
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    boundaries=[(lo,lo)]+merged+[(hi,hi)];cells=[]
    for left,right in zip(boundaries,boundaries[1:]):
        a,b=left[1],right[0]
        if a<b and all(value(p,(a+b)/2)<=0 for p in ps):cells.append((a,b))
    return cells

_BASIS=[(F(1,6),F(-1,2),F(1,2),F(-1,6)),(F(2,3),F(0),F(-1),F(1,2)),
        (F(1,6),F(1,2),F(1,2),F(-1,2)),(F(0),F(0),F(0),F(1,6))]
_BOUNDARY=((1,1,1,1),(-1,0,1,2),(F(1,3),F(-1,6),F(1,3),F(11,6)),(0,0,0,0))

def cubic_grid_coefficients(free_knots,start,goal,interpolation_steps,*,control_space='BSPLINE_3',implicit_goal=True):
    """q^(n)(s,h) numerator coefficients in h, original native grid only."""
    if control_space!='BSPLINE_3':raise ValueError('unsupported control space: '+control_space)
    if not implicit_goal:raise ValueError('explicit replicated goal not supported by this prototype')
    if isinstance(interpolation_steps,bool) or not isinstance(interpolation_steps,int) or interpolation_steps<=0:raise ValueError('invalid original interpolation steps')
    if not isinstance(free_knots,(list,tuple)) or not free_knots or not isinstance(free_knots[0],(list,tuple)) or not free_knots[0]:raise ValueError('nonempty free knot matrix required')
    dof=len(free_knots[0])
    knots=[vector(row,dof,'free knots') for row in free_knots]
    count=len(knots);dof=len(knots[0]);result=[]
    if count<=5 or any(len(row)!=dof for row in knots):raise ValueError('invalid free knots')
    # Cubic original kernel has no jerk boundary coefficients. Retain its exact
    # behavior, including supplied nonzero jerk; no overwrite of caller state.
    boundaries=[]
    for state in (start,goal):
        if not isinstance(state,dict) or any(name not in state for name in ('position','velocity','acceleration','jerk')):raise ValueError('complete actual boundary required')
        fields=[vector(state[name],dof,'boundary '+name) for name in ('position','velocity','acceleration','jerk')]
        if any(len(row)!=dof for row in fields):raise ValueError('boundary dimension mismatch')
        boundaries.append([[[F(_BOUNDARY[n][k])*fields[n][j] for n in range(4)] for j in range(dof)] for k in range(4)])
    horizon=(count+4)*interpolation_steps
    for index in range(horizon+1):
        span=min(index//interpolation_steps,count+3)
        t=F(index%interpolation_steps,interpolation_steps) if index<horizon else F(1)
        local=[[[F(0)]*4 for _ in range(dof)] for _ in range(4)]
        for k in range(4):
            raw=span-4+k
            if 0<=raw<count:
                for j in range(dof):local[k][j][0]=knots[raw][j]
        if span<4:
            for k in range(4-span):local[k]=boundaries[0][span+k]
        if span>count-1:
            size=span-count+1
            for k in range(size):local[4-size+k]=boundaries[1][k]
        derivatives=[]
        for n in range(4):
            weights=[]
            for basis in _BASIS:
                p=basis
                for _ in range(n):p=derivative(p)
                weights.append(value(p,t))
            derivatives.append([tuple(sum(weights[k]*local[k][j][power] for k in range(4)) for power in range(4)) for j in range(dof)])
        result.append(derivatives)
    return result

def propose_dt(free_knots,start,goal,steps,bounds,minimum_dt,maximum_dt,**kwargs):
    coeffs=cubic_grid_coefficients(free_knots,start,goal,steps,**kwargs);polys=[]
    dof=len(free_knots[0]);validated={}
    if not isinstance(bounds,dict):raise ValueError('original limits required')
    for name in ('position','velocity','acceleration','jerk'):
        pair=bounds.get(name)
        if not isinstance(pair,(list,tuple)) or len(pair)!=2:raise ValueError('original lower/upper '+name+' limits required')
        lower,upper=[vector(xs,dof,name+' limits') for xs in pair]
        if any(a>b for a,b in zip(lower,upper)):raise ValueError('inverted original '+name+' limits')
        validated[name]=(lower,upper)
    for point in coeffs:
        for n,name in enumerate(('position','velocity','acceleration','jerk')):
            lower,upper=validated[name]
            for j,numerator in enumerate(point[n]):
                p=list(numerator);p[n]-=upper[j];polys.append(trim(p))
                p=[-x for x in numerator];p[n]+=lower[j];polys.append(trim(p))
    lo,hi=number(minimum_dt,'minimum dt')*steps,number(maximum_dt,'maximum dt')*steps
    cells=feasible_cells(polys,lo,hi)
    if not cells:return {'status':'no_certified_positive_width_time_cell','not_global_infeasibility':True}
    a,b=cells[0];h=(a+b)/2;dt=h/steps
    # Returning a float may move the proposal. Verify its exact binary value
    # is still strictly within the same root-free cell and all inequalities.
    proposal=float(dt);actual_h=F(proposal)*steps
    if not a<actual_h<b or not all(value(p,actual_h)<=0 for p in polys):raise ArithmeticError('float proposal leaves certified real-arithmetic cell')
    return {'status':'time_proposal_only','dt_s':proposal,'earliest_certified_cell_dt_s':[float(a/steps),float(b/steps)],'grid_count':len(coeffs),
            'earliest_certified_cell_dt_rational':[str(a/steps),str(b/steps)],
            'original_inequality_count':len(polys),'all_real_arithmetic_inequalities_valid':True,'native_f32_acceptance_required':True,
            'root_box_width_knot_time':str(F(1,2**40))}
