/* SPDX-License-Identifier: Apache-2.0 */
#include "gofast/cluster.h"
#include <math.h>
#include <string.h>

static uint64_t random64(uint64_t *state) {
    uint64_t z=(*state+=UINT64_C(0x9e3779b97f4a7c15));
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
    return z^(z>>31);
}
static double distance2(const double *a, const double *b, size_t d) {
    size_t j; double sum=0;
    for (j=0;j<d;++j) { double delta=a[j]-b[j]; sum+=delta*delta; }
    return sum;
}
static gf_status closest(const double *centroids, size_t k, size_t d,
                         const double *x, size_t *label, double *distance) {
    size_t i,best=0; double min=distance2(centroids,x,d);
    if (!isfinite(min)) return GF_OVERFLOW;
    for (i=1;i<k;++i) {
        double v=distance2(centroids+i*d,x,d);
        if (!isfinite(v)) return GF_OVERFLOW;
        if (v<min) { min=v; best=i; }
    }
    *label=best; *distance=min; return GF_OK;
}
gf_status gf_kmeans_workspace(size_t rows, size_t features, size_t clusters,
                               size_t *doubles, size_t *indices) {
    size_t kd;
    if (!rows || !features || !clusters || clusters>rows || !doubles || !indices)
        return GF_INVALID_ARGUMENT;
    if (features>SIZE_MAX/clusters || features>SIZE_MAX/rows) return GF_OVERFLOW;
    kd=features*clusters;
    if (kd>(SIZE_MAX-rows)/2 || rows>SIZE_MAX-clusters) return GF_OVERFLOW;
    *doubles=2*kd+rows; *indices=rows+clusters;
    if (*doubles>SIZE_MAX/sizeof(double) || *indices>SIZE_MAX/sizeof(size_t) ||
        rows*features>SIZE_MAX/sizeof(double)) return GF_OVERFLOW;
    return GF_OK;
}
gf_status gf_kmeans_predict(const double *centroids, size_t clusters, size_t features,
                             const double *point, size_t count, size_t *label, double *distance) {
    size_t i; double value; size_t found; gf_status status;
    if (!centroids || !point || !label || !distance || !clusters || !features) return GF_INVALID_ARGUMENT;
    if (clusters>SIZE_MAX/features) return GF_OVERFLOW;
    if (count!=features) return GF_DIMENSION_MISMATCH;
    for (i=0;i<features;++i) if (!isfinite(point[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<clusters*features;++i) if (!isfinite(centroids[i])) return GF_INVALID_ARGUMENT;
    status=closest(centroids,clusters,features,point,&found,&value);
    if (status!=GF_OK) return status;
    *label=found; *distance=value; return GF_OK;
}
gf_status gf_kmeans_fit(const double *points, size_t rows, size_t d,
                         const gf_kmeans_config *config, double *output,
                         size_t output_count, size_t *labels, size_t label_count,
                         gf_kmeans_report *report, double *scratch, size_t scratch_count,
                         size_t *indices, size_t index_count) {
    size_t need,ineed,k,kd,i,j,c,run,it,restarts,maxiter,*current,*counts;
    double *centers,*sums,*dist,best=0; uint64_t rng; gf_status st; int have_best=0;
    gf_kmeans_report best_report={0,0,0};
    if (!points || !config || !output || !labels || !report || !scratch || !indices)
        return GF_INVALID_ARGUMENT;
    k=config->clusters;
    st=gf_kmeans_workspace(rows,d,k,&need,&ineed); if (st!=GF_OK) return st;
    kd=k*d; if (output_count<kd || label_count<rows || scratch_count<need || index_count<ineed)
        return GF_BUFFER_TOO_SMALL;
    for (i=0;i<rows*d;++i) if (!isfinite(points[i])) return GF_INVALID_ARGUMENT;
    centers=scratch; sums=centers+kd; dist=sums+kd; current=indices; counts=indices+rows;
    rng=config->seed; restarts=config->restarts?config->restarts:10;
    maxiter=config->max_iterations?config->max_iterations:300;
    for (run=0;run<restarts;++run) {
        double inertia=0; int converged=0;
        i=(size_t)(random64(&rng)%rows); memcpy(centers,points+i*d,d*sizeof(double));
        for (i=0;i<rows;++i) { dist[i]=distance2(points+i*d,centers,d); if (!isfinite(dist[i])) return GF_OVERFLOW; }
        for (c=1;c<k;++c) {
            double total=0,r; size_t selected=(size_t)(random64(&rng)%rows);
            for (i=0;i<rows;++i) total+=dist[i];
            if (!isfinite(total)) return GF_OVERFLOW;
            if (total>0) {
                r=(double)(random64(&rng)>>11)*(1.0/9007199254740992.0)*total;
                for (i=0;i<rows;++i) { r-=dist[i]; if (r<=0) { selected=i; break; } }
            }
            memcpy(centers+c*d,points+selected*d,d*sizeof(double));
            for (i=0;i<rows;++i) {
                double x=distance2(points+i*d,centers+c*d,d);
                if (!isfinite(x)) return GF_OVERFLOW;
                if (x<dist[i]) dist[i]=x;
            }
        }
        for (i=0;i<rows;++i) current[i]=SIZE_MAX;
        for (it=0;it<maxiter;++it) {
            int changed=0;
            memset(sums,0,kd*sizeof(double)); memset(counts,0,k*sizeof(size_t));
            for (i=0;i<rows;++i) {
                size_t label; double dd;
                st=closest(centers,k,d,points+i*d,&label,&dd); if (st!=GF_OK) return st;
                if (current[i]!=label) changed=1;
                current[i]=label; counts[label]++;
                for (j=0;j<d;++j) { sums[label*d+j]+=points[i*d+j]; if (!isfinite(sums[label*d+j])) return GF_OVERFLOW; }
            }
            if (!changed) { converged=1; ++it; break; }
            for (c=0;c<k;++c) if (counts[c])
                for (j=0;j<d;++j) centers[c*d+j]=sums[c*d+j]/(double)counts[c];
            for (c=0;c<k;++c) if (!counts[c]) {
                size_t far=SIZE_MAX; double farthest=-1;
                for (i=0;i<rows;++i) if (counts[current[i]]>1) {
                    double dd=distance2(points+i*d,centers+current[i]*d,d);
                    if (!isfinite(dd)) return GF_OVERFLOW;
                    if (dd>farthest) { farthest=dd; far=i; }
                }
                if (far!=SIZE_MAX) {
                    size_t donor=current[far];
                    for (j=0;j<d;++j) {
                        sums[donor*d+j]-=points[far*d+j];
                        centers[c*d+j]=points[far*d+j];
                        centers[donor*d+j]=sums[donor*d+j]/(double)(counts[donor]-1);
                    }
                    --counts[donor]; counts[c]=1; current[far]=c;
                }
            }
        }
        for (i=0;i<rows;++i) {
            double dd; st=closest(centers,k,d,points+i*d,&current[i],&dd); if (st!=GF_OK) return st;
            inertia+=dd; if (!isfinite(inertia)) return GF_OVERFLOW;
        }
        if (!have_best || inertia<best) {
            best=inertia; have_best=1; memcpy(output,centers,kd*sizeof(double));
            memcpy(labels,current,rows*sizeof(size_t));
            best_report.inertia=inertia; best_report.iterations=it; best_report.converged=converged;
        }
    }
    *report=best_report; return GF_OK;
}
gf_status gf_silhouette(const double *points, size_t rows, size_t d,
                         const size_t *labels, size_t k, size_t *sizes,
                         double *sums, double *score) {
    size_t i,j,c; double total=0;
    if (!points || !labels || !sizes || !sums || !score || rows<2 || !d || !k) return GF_INVALID_ARGUMENT;
    if (rows>SIZE_MAX/d || rows*d>SIZE_MAX/sizeof(*points) ||
        k>SIZE_MAX/sizeof(*sizes) || k>SIZE_MAX/sizeof(*sums)) return GF_OVERFLOW;
    memset(sizes,0,k*sizeof(*sizes));
    for (i=0;i<rows*d;++i) if (!isfinite(points[i])) return GF_INVALID_ARGUMENT;
    for (i=0;i<rows;++i) { if (labels[i]>=k) return GF_INVALID_ARGUMENT; ++sizes[labels[i]]; }
    for (i=0;i<rows;++i) {
        double a,b=INFINITY; size_t own=labels[i];
        if (sizes[own]==1) continue;
        memset(sums,0,k*sizeof(*sums));
        for (j=0;j<rows;++j) if (i!=j) {
            double dd=distance2(points+i*d,points+j*d,d);
            if (!isfinite(dd)) return GF_OVERFLOW;
            sums[labels[j]]+=sqrt(dd);
            if (!isfinite(sums[labels[j]])) return GF_OVERFLOW;
        }
        a=sums[own]/(double)(sizes[own]-1);
        for (c=0;c<k;++c) if (c!=own && sizes[c]) {
            double average=sums[c]/(double)sizes[c]; if (average<b) b=average;
        }
        if (isfinite(b) && fmax(a,b)>0) total+=(b-a)/fmax(a,b);
    }
    *score=total/(double)rows; return GF_OK;
}
