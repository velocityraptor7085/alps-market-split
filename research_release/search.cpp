// Bounded iterative-deepening CVP completion. Caller checks all answers exactly.
// Gaussian discrepancy cost inspired by SailSearch (arXiv:2611.25087 Appendix D).
// Box projection test: Wassermann, doi:10.1007/s12532-026-00328-z.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int grid = 128;
constexpr double eps = 1e-7;
struct Search {
    const int n, d, p;
    const double *r, *y, *qt, *offset;
    const double radius;
    const int64_t cap;
    int64_t *z;
    int64_t nodes = 0;
    std::vector<double> projections, norm;

    Search(int n, int d, int p, const double *r, const double *y, const double *qt,
           const double *off, double radius, int64_t cap, int64_t *z)
        : n(n), d(d), p(p), r(r), y(y), qt(qt), offset(off), radius(radius), cap(cap), z(z),
          projections((d+1)*n), norm(d*(grid+1)) {
        std::copy(off, off+n, projections.begin()+d*n);
        for (int j=0;j<d;j++) {
            double a=2*r[j*d+j]*r[j*d+j];
            double base=0;
            for (int i=0;i<=grid;i++) {
                double f=0.5*i/grid, sum=1;
                for (int k=1;k<=40;k++) {
                    double pos=std::exp(-a*k*(k-2*f));
                    sum+=pos+std::exp(-a*k*(k+2*f));
                    if (pos<1e-14) break;
                }
                if (i==0) base=std::log(sum);
                norm[j*(grid+1)+i]=std::log(sum)-base;
            }
        }
    }

    double center(int j) const {
        double t=y[j];
        for(int k=j+1;k<d;k++) t-=r[j*d+k]*z[k];
        return t/r[j*d+j];
    }

    // v is a projection of x - 1/2 onto the already fixed orthogonal components.
    // For any binary completion: ||v||^2 = v.(x - 1/2) <= ||v||_1/2.
    bool extend(int j, double residual, double used) {
        double *v=projections.data()+j*n;
        double l1=0;
        for(int k=0;k<n;k++) {
            v[k]=v[n+k]+residual*qt[j*n+k];
            l1+=std::abs(v[k]);
        }
        return used+(n*0.25-radius)<=0.5*l1+eps;
    }

    bool visit(int j, double used, double slack) {
        if(j<0) return true;
        double c=center(j), first=std::nearbyint(c);
        if (!std::isfinite(first) || std::abs(first)>1e8) return false;
        double f=c-first, h=r[j*d+j];
        double base=norm[j*(grid+1)+std::min(grid,int(std::abs(f)*2*grid+0.5))];
        int sign=f>=0?1:-1;
        for (int rank=0;rank<=8 && nodes<cap;rank++) {
            int delta=sign*((rank+1)/2)*(rank%2?1:-1);
            double res=h*(delta-f), dist=used+res*res;
            double loss=base+2*h*h*delta*(delta-2*f);
            if(dist>radius+eps || loss>slack+eps) break;
            ++nodes;
            z[j]=int64_t(first)+delta;
            if(extend(j,res,dist) && visit(j-1,dist,slack-loss)) return true;
        }
        return false;
    }

    int solve(int count, const int64_t *tails) {
        std::vector<double> tail_loss(count,0), tail_dist(count,0);
        std::vector<double> roots(count*n);
        const int k=d-p;
        for(int t=0;t<count;t++) {
            std::copy(tails+t*k,tails+(t+1)*k,z+p);
            for(int j=d-1;j>=p;j--) {
                double c=center(j), f=c-std::nearbyint(c), h=r[j*d+j];
                double res=h*(z[j]-c);
                tail_dist[t]+=res*res;
                tail_loss[t]+=norm[j*(grid+1)+std::min(grid,int(std::abs(f)*2*grid+0.5))]
                              +2*(res*res-h*h*f*f);
                if (tail_dist[t]>radius+eps || !extend(j,res,tail_dist[t])) {
                    tail_dist[t]=radius+1; break;
                }
            }
            std::copy_n(projections.data()+p*n,n,roots.data()+t*n);
        }
        // Each cost contour visits all surviving suffixes before widening the search.
        double bound=1.0, step=1.0;
        int64_t prior=0;
        for(int pass=0;pass<64 && nodes<cap;pass++) {
            int64_t start=nodes;
            for (int t=0;t<count && nodes<cap;t++) {
                if(tail_loss[t]>bound || tail_dist[t]>radius+eps) continue;
                std::copy(tails+t*k,tails+(t+1)*k,z+p);
                std::copy_n(roots.data()+t*n,n,projections.data()+p*n);
                if(visit(p-1,tail_dist[t],bound-tail_loss[t])) return t;
            }
            int64_t visited=nodes-start;
            if(prior>0 && visited>prior) step=std::clamp(step*std::log(3.)/std::log(double(visited)/prior),0.5,3.);
            else step=2.0;
            prior=visited; bound+=step;
            if(bound>2*radius+d*0.7+2) break;
        }
        return -1;
    }
};
}

extern "C" int search_v2(int n,int d,int p,const double *r,const double *y,const double *qt,
                         const double *offset,double radius,int64_t cap,int count,
                         const int64_t *tails,int64_t *z,int64_t *nodes) {
    Search s(n,d,p,r,y,qt,offset,radius,cap,z);
    int result=s.solve(count,tails);
    *nodes=s.nodes;
    return result;
}
