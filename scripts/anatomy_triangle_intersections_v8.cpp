// Local nonadjacent triangle intersection audit; BVH broad phase, exact
// triangle-edge/plane crossings and projected coplanar overlap narrow phase.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
struct V { double x,y,z; double operator[](int k)const{return k==0?x:k==1?y:z;} };
V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
double norm(V a){return std::sqrt(dot(a,a));}
struct Box {V lo{1e30,1e30,1e30},hi{-1e30,-1e30,-1e30};};
Box unite(Box a,Box b){return {{std::min(a.lo.x,b.lo.x),std::min(a.lo.y,b.lo.y),std::min(a.lo.z,b.lo.z)}, {std::max(a.hi.x,b.hi.x),std::max(a.hi.y,b.hi.y),std::max(a.hi.z,b.hi.z)}};}
bool overlap(Box a,Box b){for(int k=0;k<3;k++)if(a.hi[k]<b.lo[k]-1e-10||b.hi[k]<a.lo[k]-1e-10)return false;return true;}
struct Face { std::array<uint32_t,3> v; uint32_t id; bool affected; Box box; V center; };
struct Node {Box box;int begin,end,left=-1,right=-1;bool affected=false;};
std::vector<V> vertices;std::vector<Face> faces;std::vector<int> order;std::vector<Node> nodes;
int build(int b,int e){
 int id=nodes.size();nodes.push_back({});Node n;n.begin=b;n.end=e;
 for(int i=b;i<e;i++){n.box=unite(n.box,faces[order[i]].box);n.affected|=faces[order[i]].affected;}
 if(e-b>8){V d=n.box.hi-n.box.lo;int axis=d.y>d.x?1:0;if(d.z>d[axis])axis=2;int m=(b+e)/2;
  std::nth_element(order.begin()+b,order.begin()+m,order.begin()+e,[axis](int x,int y){return faces[x].center[axis]<faces[y].center[axis];});
  n.left=build(b,m);n.right=build(m,e);
 }nodes[id]=n;return id;
}
bool edgeTriangle(V a,V b,V p,V q,V r){
 V d=b-a,e1=q-p,e2=r-p,h=cross(d,e2);double det=dot(e1,h);
 if(std::abs(det)<=1e-12*norm(d)*norm(e1)*norm(e2))return false;
 V s=a-p;double u=dot(s,h)/det;V k=cross(s,e1);double v=dot(d,k)/det,t=dot(e2,k)/det;
 const double e=1e-8;return u>=-e&&v>=-e&&u+v<=1+e&&t>=-e&&t<=1+e;
}
using P=std::array<double,2>;
double turn(P a,P b,P c){return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);}
bool strictlyInside(P a,const std::array<P,3>& t){double x=turn(t[0],t[1],a),y=turn(t[1],t[2],a),z=turn(t[2],t[0],a);return (x>1e-16&&y>1e-16&&z>1e-16)||(x< -1e-16&&y< -1e-16&&z< -1e-16);}
bool coplanarOverlap(const std::array<V,3>& a,const std::array<V,3>& b,V n){
 int drop=std::abs(n.y)>std::abs(n.x)?1:0;if(std::abs(n.z)>std::abs(n[drop]))drop=2;
 std::array<P,3> x,y;for(int i=0;i<3;i++){int k=0;for(int j=0;j<3;j++)if(j!=drop){x[i][k]=a[i][j];y[i][k]=b[i][j];k++;}}
 for(int i=0;i<3;i++)if(strictlyInside(x[i],y)||strictlyInside(y[i],x))return true;
 P cx{(x[0][0]+x[1][0]+x[2][0])/3.,(x[0][1]+x[1][1]+x[2][1])/3.};
 P cy{(y[0][0]+y[1][0]+y[2][0])/3.,(y[0][1]+y[1][1]+y[2][1])/3.};
 if(strictlyInside(cx,y)||strictlyInside(cy,x))return true;
 for(int i=0;i<3;i++)for(int j=0;j<3;j++){
  double p=turn(x[i],x[(i+1)%3],y[j]),q=turn(x[i],x[(i+1)%3],y[(j+1)%3]);
  double r=turn(y[j],y[(j+1)%3],x[i]),s=turn(y[j],y[(j+1)%3],x[(i+1)%3]);
  if(p*q< -1e-32&&r*s< -1e-32)return true;
 }return false;
}
int intersects(const Face& a,const Face& b){
 for(auto i:a.v)for(auto j:b.v)if(i==j)return 0;
 if(!overlap(a.box,b.box))return 0;
 std::array<V,3>x,y;for(int i=0;i<3;i++){x[i]=vertices[a.v[i]];y[i]=vertices[b.v[i]];}
 V na=cross(x[1]-x[0],x[2]-x[0]),nb=cross(y[1]-y[0],y[2]-y[0]);double la=norm(na),lb=norm(nb);
 if(la<1e-18||lb<1e-18)return 0;
 if(norm(cross(na,nb))<1e-9*la*lb&&std::abs(dot(na,y[0]-x[0]))<1e-9*la)return coplanarOverlap(x,y,na)?2:0;
 for(int i=0;i<3;i++)if(edgeTriangle(x[i],x[(i+1)%3],y[0],y[1],y[2])||edgeTriangle(y[i],y[(i+1)%3],x[0],x[1],x[2]))return 1;
 return 0;
}
struct Hit {uint32_t a,b;int type;};std::vector<Hit> hits;uint64_t narrow=0;
void visit(int a,int b){
 const Node &x=nodes[a],&y=nodes[b];if(!(x.affected||y.affected)||!overlap(x.box,y.box))return;
 if(a==b&&x.left>=0){visit(x.left,x.left);visit(x.left,x.right);visit(x.right,x.right);return;}
 if(x.left<0&&y.left<0){for(int i=x.begin;i<x.end;i++)for(int j=y.begin;j<y.end;j++){
   int ai=order[i],bi=order[j];if(ai==bi||(a==b&&ai>bi)||!(faces[ai].affected||faces[bi].affected))continue;
   if(!overlap(faces[ai].box,faces[bi].box))continue;narrow++;int kind=intersects(faces[ai],faces[bi]);
   if(kind)hits.push_back({std::min(faces[ai].id,faces[bi].id),std::max(faces[ai].id,faces[bi].id),kind});
  }return;}
 if(y.left<0||(x.left>=0&&(x.end-x.begin>=y.end-y.begin))){visit(x.left,b);visit(x.right,b);}else{visit(a,y.left);visit(a,y.right);}
}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream f(argv[1],std::ios::binary);uint32_t nv,nf;f.read((char*)&nv,4);f.read((char*)&nf,4);vertices.resize(nv);f.read((char*)vertices.data(),nv*sizeof(V));faces.resize(nf);
 for(auto &t:faces){f.read((char*)t.v.data(),12);f.read((char*)&t.id,4);uint8_t flag;f.read((char*)&flag,1);t.affected=flag;
  for(auto v:t.v){Box one;one.lo=one.hi=vertices[v];t.box=unite(t.box,one);}t.center=(vertices[t.v[0]]+vertices[t.v[1]]+vertices[t.v[2]])*(1./3.);}
 if(!f)return 3;order.resize(nf);std::iota(order.begin(),order.end(),0);nodes.reserve(2*nf);build(0,nf);visit(0,0);
 std::sort(hits.begin(),hits.end(),[](Hit a,Hit b){return a.a<b.a||(a.a==b.a&&a.b<b.b);});
 std::ofstream o(argv[2]);o<<"{\"narrow_pairs\":"<<narrow<<",\"intersections\":[";
 for(size_t i=0;i<hits.size();i++){if(i)o<<",";o<<"["<<hits[i].a<<","<<hits[i].b<<","<<hits[i].type<<"]";}o<<"]}\n";
 std::cout<<"faces="<<nf<<" narrow_pairs="<<narrow<<" intersections="<<hits.size()<<"\n";
}
