#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

#include "gaussian_worker.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <thread>
#include <vector>

namespace {
using Vec3 = std::array<double, 3>;
using Matrix = std::array<Vec3, 3>;
using Clock = std::chrono::steady_clock;
constexpr double near_z = 1e-9;
constexpr int invalid = -1;

Vec3 add(Vec3 a, Vec3 b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec3 sub(Vec3 a, Vec3 b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
double dot(Vec3 a, Vec3 b) { return (a[0]*b[0] + a[1]*b[1]) + a[2]*b[2]; }
Vec3 apply_matrix(const Matrix& m, Vec3 p) {
    return {dot(m[0], p), dot(m[1], p), dot(m[2], p)};
}
double millis(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}

template<class T> T read(std::istream& stream) {
    T value{};
    if (!stream.read(reinterpret_cast<char*>(&value), sizeof value)) {
        throw std::runtime_error("Incomplete scene data");
    }
    return value;
}
template<class T> std::vector<T> read_vector(std::istream& stream, std::size_t n) {
    std::vector<T> result(n);
    if (!stream.read(reinterpret_cast<char*>(result.data()), n * sizeof(T))) {
        throw std::runtime_error("Incomplete scene data array");
    }
    return result;
}
template<class T> void write_vector(std::ostream& stream, const std::vector<T>& data) {
    if (!stream.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(T))) {
        throw std::runtime_error("Cannot write output buffers");
    }
}

struct Observation {
    std::int32_t piece, frame, patch, first, count, normal_valid;
    Vec3 center, normal, low, high;
};
struct Camera {
    Vec3 center;
    Matrix k, r;
    Vec3 t;
};
struct Scene {
    int width, height, num_pieces;
    bool single_view;
    std::vector<Vec3> points, centers;
    std::vector<std::array<std::uint8_t, 3>> rgb;
    std::vector<int> source, pixel;
    std::vector<int> point_piece;
    std::vector<Observation> observations;
    std::vector<Camera> cameras;
};

Scene load_scene(const std::filesystem::path& path) {
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(int) == 4 && sizeof(Observation) == 120 && sizeof(Camera) == 192);
    std::ifstream stream(path, std::ios::binary);
    if (read<std::array<char,8>>(stream) != std::array<char,8>{'V','P','4','P','O','I','N','1'}) {
        throw std::runtime_error("Invalid VP4 scene header");
    }
    auto h = read<std::array<int,8>>(stream);
    if (*std::min_element(h.begin(),h.end()-1) <= 0 || h.back() < 0 || h.back() > 1) {
        throw std::runtime_error("Invalid VP4 dimensions");
    }
    Scene s{};
    s.width = h[0]; s.height = h[1]; s.num_pieces = h[4]; s.single_view = h[7];
    s.points = read_vector<Vec3>(stream,h[2]);
    s.rgb = read_vector<std::array<std::uint8_t,3>>(stream,h[2]);
    s.source = read_vector<int>(stream,h[2]);
    s.pixel = read_vector<int>(stream,h[2]);
    s.observations = read_vector<Observation>(stream,h[3]);
    s.centers = read_vector<Vec3>(stream,h[5]);
    s.cameras = read_vector<Camera>(stream,h[6]);
    int next = 0;
    for (const auto& obs : s.observations) {
        if (obs.piece<0 || obs.piece>=s.num_pieces || obs.frame<0 || obs.frame>=h[5]
                || obs.first != next || obs.count<=0 || obs.count > h[2]-next) {
            throw std::runtime_error("Invalid VP4 observation range");
        }
        next += obs.count;
    }
    if (next != h[2] || stream.peek()!=std::char_traits<char>::eof()) {
        throw std::runtime_error("VP4 observation store size mismatch");
    }
    s.point_piece.resize(s.points.size());
    for (const auto& obs : s.observations) {
        std::fill_n(s.point_piece.begin()+obs.first,obs.count,obs.piece);
    }
    return s;
}

struct Projected { int pixel; double z; };
Projected project(Vec3 p,const Camera& c,int w,int h) {
    auto q = add(apply_matrix(c.r,p),c.t);
    if (!(q[2]>near_z && std::isfinite(q[2]))) return {invalid,0};
    auto screen = apply_matrix(c.k,q);
    auto u=std::nearbyint(screen[0]/screen[2]), v=std::nearbyint(screen[1]/screen[2]);
    if (!(u>=0 && u<w && v>=0 && v<h)) return {invalid,0};
    return {static_cast<int>(v)*w+static_cast<int>(u),q[2]};
}

struct Bounds {
    Vec3 low,high;
};

void grow(Bounds& a,const Bounds& b) {
    for (int i=0;i<3;++i) {
        a.low[i]=std::min(a.low[i],b.low[i]);
        a.high[i]=std::max(a.high[i],b.high[i]);
    }
}

struct Frustum {
    std::array<Vec3,5> planes;
    std::array<double,5> translation{};
    Frustum(const Camera& c,int w,int h) {
        auto scaled=[](Vec3 v,double x){ return Vec3{v[0]*x,v[1]*x,v[2]*x}; };
        const std::array<Vec3,5> input{
            add(c.k[0],scaled(c.k[2],.5)), sub(scaled(c.k[2],w-.5),c.k[0]),
            add(c.k[1],scaled(c.k[2],.5)), sub(scaled(c.k[2],h-.5),c.k[1]), Vec3{0,0,1}
        };
        for (std::size_t p=0;p<input.size();++p) {
            for (int axis=0;axis<3;++axis) {
                planes[p][axis]=dot(input[p],{c.r[0][axis],c.r[1][axis],c.r[2][axis]});
            }
            translation[p]=dot(input[p],c.t);
        }
        translation.back()-=near_z;
    }
    bool intersects(Vec3 low,Vec3 high,int mask=31) const {
        for (std::size_t p=0;p<planes.size();++p) {
            if (!(mask & (1<<p))) continue;
            Vec3 corner{};
            for (int axis=0;axis<3;++axis) {
                corner[axis]=planes[p][axis]>0?high[axis]:low[axis];
            }
            if (dot(planes[p],corner)+translation[p]<-1e-12) return false;
        }
        return true;
    }
    int remaining_planes(const Bounds& box,int mask) const {
        for (std::size_t p=0;p<planes.size();++p) {
            if (!(mask & (1<<p))) continue;
            Vec3 near_corner{},far_corner{};
            for (int axis=0;axis<3;++axis) {
                const bool positive=planes[p][axis]>0;
                near_corner[axis]=positive?box.low[axis]:box.high[axis];
                far_corner[axis]=positive?box.high[axis]:box.low[axis];
            }
            if (dot(planes[p],far_corner)+translation[p]<-1e-12) return -1;
            // Keep boundary planes active where floating-point roundoff may matter.
            if (dot(planes[p],near_corner)+translation[p]>1e-12) mask&=~(1<<p);
        }
        return mask;
    }
};

class PieceBvh {
    struct Piece { Bounds box; int first,last; };
    struct Node { Bounds box; int first,last,right=-1; };
    std::vector<Piece> pieces;
    std::vector<Node> nodes;
    static constexpr int leaf_size=8;
public:
    static constexpr std::uint8_t rejected=32;
private:

    int build(int first,int last) {
        Bounds box=pieces[first].box;
        Vec3 center=add(box.low,box.high);
        Bounds centers{center,center};
        for (int i=first+1;i<last;++i) {
            const auto& b=pieces[i].box;
            grow(box,b);
            center=add(b.low,b.high);
            grow(centers,{center,center});
        }
        const int idx=static_cast<int>(nodes.size());
        nodes.push_back({box,first,last});
        if (last-first<=leaf_size) return idx;
        const auto span=sub(centers.high,centers.low);
        const int axis=std::max_element(span.begin(),span.end())-span.begin();
        const int mid=(first+last)/2;
        std::nth_element(pieces.begin()+first,pieces.begin()+mid,pieces.begin()+last,[axis](const Piece& a,const Piece& b) {
            const auto key=[axis](const Piece& p) { return std::tuple(p.box.low[axis]+p.box.high[axis],p.first); };
            return key(a)<key(b);
        });
        build(first,mid);
        nodes[idx].right=build(mid,last);
        return idx;
    }

    template<class Visit>
    void traverse(int i,const Frustum& frustum,int mask,Visit& visit,int& box_tests) const {
        const auto& node=nodes[i];
        ++box_tests;
        mask=frustum.remaining_planes(node.box,mask);
        // Candidate masks start clear; a fully contained subtree requires no writes.
        if (!mask) return;
        if (mask<0 || node.right<0) {
            for (int p=node.first;p<node.last;++p) {
                const auto& piece=pieces[p];
                const int piece_mask=mask<0?-1:(++box_tests,frustum.remaining_planes(piece.box,mask));
                if (piece_mask) visit(piece.first,piece.last,piece_mask<0?rejected:piece_mask);
            }
        } else {
            traverse(i+1,frustum,mask,visit,box_tests);
            traverse(node.right,frustum,mask,visit,box_tests);
        }
    }
public:
    explicit PieceBvh(const Scene& scene) {
        const auto& observations=scene.observations;
        for (int i=0;i<static_cast<int>(observations.size());) {
            const auto& a=observations[i];
            Piece piece{{a.low,a.high},i,i+1};
            while (piece.last<static_cast<int>(observations.size()) && observations[piece.last].piece==a.piece) {
                const auto& b=observations[piece.last++];
                grow(piece.box,{b.low,b.high});
            }
            pieces.push_back(piece);
            i=piece.last;
        }
        if (!pieces.empty()) build(0,pieces.size());
    }
    template<class Visit> void visit(const Frustum& frustum,Visit& accept,int& box_tests) const {
        if (!nodes.empty()) traverse(0,frustum,31,accept,box_tests);
    }
};

struct Timing {
    double visibility{}, selection{}, draw{};
    int submitted{},box_tests{},visited_observations{};
};

class Renderer {
    const Scene& s;
    std::optional<PieceBvh> index;
    std::vector<Projected> projections;
    std::vector<int> available;
    std::vector<std::uint8_t> candidate_planes;
    std::vector<double> distance, nearest_z;
public:
    std::vector<int> winner, chosen;
    std::vector<float> depth;
    std::vector<std::array<std::uint8_t,3>> colors;

    explicit Renderer(const Scene& scene,bool use_bvh=true)
      : s(scene), projections(s.points.size()),
        distance(s.centers.size()), nearest_z(s.width*s.height), winner(s.width*s.height),
        chosen(s.num_pieces), depth(s.width*s.height), colors(s.width*s.height) {
        available.reserve(s.observations.size());
        if (use_bvh && !s.single_view) {
            index.emplace(s);
            candidate_planes.resize(s.observations.size());
        }
    }
    Timing render(const Camera& c,bool normal_check,bool draw_points=true) {
        const auto start=Clock::now();
        for (std::size_t i=0;i<s.centers.size();++i) {
            const auto delta=sub(c.center,s.centers[i]);
            distance[i]=std::sqrt(dot(delta,delta));
        }
        const auto closest=std::min_element(distance.begin(),distance.end())-distance.begin();
        const Frustum frustum(c,s.width,s.height);
        available.clear();
        int box_tests=0,visited=0;
        auto check=[&](int i,int mask) {
            ++visited;
            const auto& o=s.observations[i];
            if (s.single_view && o.frame!=closest) return;
            if (mask) {
                ++box_tests;
                if (!frustum.intersects(o.low,o.high,mask)) return;
            }
            if (normal_check && o.normal_valid && dot(o.normal,sub(c.center,o.center))<0) return;
            bool inside=false;
            for (int p=o.first;p<o.first+o.count;++p) {
                projections[p]=project(s.points[p],c,s.width,s.height);
                inside |= projections[p].pixel>=0;
            }
            if (inside) available.push_back(i);
        };
        if (index) {
            std::fill(candidate_planes.begin(),candidate_planes.end(),0);
            auto mark=[&](int first,int last,int mask) {
                std::fill(candidate_planes.begin()+first,candidate_planes.begin()+last,mask);
            };
            index->visit(frustum,mark,box_tests);
            // Tree traversal resolves candidates; point reads still follow the packed array order.
            for (int i=0;i<static_cast<int>(candidate_planes.size());++i) {
                const auto mask=candidate_planes[i];
                if (mask!=PieceBvh::rejected) check(i,mask);
            }
        } else for (int i=0;i<static_cast<int>(s.observations.size());++i) {
            check(i,s.single_view?0:31);
        }
        const auto after_visibility=Clock::now();
        std::fill(chosen.begin(),chosen.end(),invalid);
        const auto rank=[this](int i) {
            const auto& o=s.observations[i];
            return std::tuple(distance[o.frame],o.frame,o.patch,i);
        };
        for (int i:available) {
            const auto& o=s.observations[i];
            int& selected=chosen[o.piece];
            if (selected==invalid || rank(i)<rank(selected)) selected=i;
        }
        const auto after_selection=Clock::now();
        if (!draw_points) return {millis(start,after_visibility),millis(after_visibility,after_selection)};
        std::fill(winner.begin(),winner.end(),invalid);
        std::fill(nearest_z.begin(),nearest_z.end(),std::numeric_limits<double>::infinity());
        int submitted=0;
        for (const int selected : chosen) {
            if (selected==invalid) continue;
            const auto& o=s.observations[selected];
            submitted+=o.count;
            for (int p=o.first;p<o.first+o.count;++p) {
                const auto [at,z]=projections[p];
                if (at<0) continue;
                const int current=winner[at];
                if (z<nearest_z[at] || (z==nearest_z[at] && current>=0
                       && std::tie(s.source[p],s.pixel[p])<std::tie(s.source[current],s.pixel[current]))) {
                    nearest_z[at]=z;
                    winner[at]=p;
                }
            }
        }
        for (std::size_t i=0;i<winner.size();++i) {
            const int p=winner[i];
            depth[i]=p>=0?static_cast<float>(nearest_z[i]):std::numeric_limits<float>::quiet_NaN();
            colors[i]=p>=0?s.rgb[p]:std::array<std::uint8_t,3>{};
        }
        const auto end=Clock::now();
        return {millis(start,after_visibility),millis(after_visibility,after_selection),
                millis(after_selection,end),submitted,box_tests,visited};
    }
    void save(const std::filesystem::path& path) const {
        std::ofstream stream(path,std::ios::binary);
        write_vector(stream,chosen);
        write_vector(stream,winner);
        write_vector(stream,depth);
        write_vector(stream,colors);
    }
};

class Viewer {
    Display* display{};
    Window window{};
    GC gc{};
    XImage* image{};
    XFontStruct* controls_font{};
    Atom close_atom{};
    int width, height;
    int window_width, controls_height;
    static unsigned long channel(std::uint8_t val,unsigned long mask) {
        const auto shift=std::countr_zero(mask);
        return ((static_cast<unsigned long>(val)*(mask>>shift)+127)/255)<<shift;
    }
    unsigned long pixel(std::uint8_t r,std::uint8_t g,std::uint8_t b) const {
        return channel(r,image->red_mask)|channel(g,image->green_mask)|channel(b,image->blue_mask);
    }
    void draw_controls(const char* mode,const char* methods) {
        XSetForeground(display,gc,pixel(20,25,34));
        XFillRectangle(display,window,gc,0,height,window_width,controls_height);
        auto text=[&](int x,int row,const char* value) {
            XDrawString(display,window,gc,x,height+18+16*row,value,static_cast<int>(std::strlen(value)));
        };
        XSetForeground(display,gc,pixel(130,218,249));
        text(12,0,mode);
        XSetForeground(display,gc,pixel(229,235,243));
        if (methods) text(354,0,methods);
        text(12,1,"C: source / patch colors    O: overlay on / off");
        text(12,2,"RMB drag: look (Y-up)    WASD: move    Q/E: down / up    IJKL: turn");
        text(12,3,"Left/Right: frame    Space: play / pause    Home: reset    P: save camera    Esc: quit");
        text(12,4,"1: RGB    2: depth    3: sources    4: coverage    5: edges    6: patches");
    }
public:
    Viewer(int w,int h,bool with_controls=false):width(w),height(h),
        window_width(with_controls?std::max(w,560):w),controls_height(with_controls?92:0) {
        display=XOpenDisplay(nullptr);
        if (!display) throw std::runtime_error("Could not connect to X11 display");
        const int screen=DefaultScreen(display);
        auto visual=DefaultVisual(display,screen);
        if (visual->c_class!=TrueColor) throw std::runtime_error("Viewer needs an X11 TrueColor visual");
        window=XCreateSimpleWindow(display,RootWindow(display,screen),0,0,window_width,h+controls_height,0,0,0);
        XSizeHints hints{}; hints.flags=PMinSize|PMaxSize;
        hints.min_width=hints.max_width=window_width; hints.min_height=hints.max_height=h+controls_height;
        XSetWMNormalHints(display,window,&hints);
        XStoreName(display,window,"VP4 C++ point renderer");
        XSelectInput(display,window,ExposureMask|KeyPressMask|KeyReleaseMask|StructureNotifyMask
                     |ButtonPressMask|ButtonReleaseMask|ButtonMotionMask|FocusChangeMask);
        close_atom=XInternAtom(display,"WM_DELETE_WINDOW",False);
        XSetWMProtocols(display,window,&close_atom,1);
        gc=XCreateGC(display,window,0,nullptr);
        if (with_controls) {
            controls_font=XLoadQueryFont(display,"fixed");
            if (controls_font) XSetFont(display,gc,controls_font->fid);
        }
        image=XCreateImage(display,visual,DefaultDepth(display,screen),ZPixmap,0,nullptr,w,h,32,0);
        if (!image) throw std::runtime_error("Could not create XImage");
        image->data=static_cast<char*>(std::calloc(h,image->bytes_per_line));
        if (!image->data) throw std::bad_alloc();
        XMapRaised(display,window);
        // Mapping is asynchronous when a window manager owns the root window.
        const auto deadline=Clock::now()+std::chrono::seconds(3);
        XWindowAttributes attributes{};
        do {
            if (!XGetWindowAttributes(display,window,&attributes))
                throw std::runtime_error("Could not query X11 window state");
            if (attributes.map_state==IsViewable) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        } while (Clock::now()<deadline);
        if (attributes.map_state!=IsViewable) throw std::runtime_error("Window manager did not map the viewer");
    }
    ~Viewer() {
        if (image) XDestroyImage(image);
        if (controls_font) XFreeFont(display,controls_font);
        if (display) { XFreeGC(display,gc); XDestroyWindow(display,window); XCloseDisplay(display); }
    }
    double present(const std::vector<std::array<std::uint8_t,3>>& rgb,const char* mode=nullptr,const char* methods=nullptr) {
        const auto start=Clock::now();
        const bool common=image->bits_per_pixel==32 && image->byte_order==LSBFirst
                          && image->red_mask==0xff0000 && image->green_mask==0xff00 && image->blue_mask==0xff;
        for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
            const auto [r,g,b]=rgb[y*width+x];
            if (common) {
                auto* at=image->data+y*image->bytes_per_line+4*x;
                at[0]=static_cast<char>(b); at[1]=static_cast<char>(g);
                at[2]=static_cast<char>(r); at[3]=0;
            } else {
                XPutPixel(image,x,y,pixel(r,g,b));
            }
        }
        XPutImage(display,window,gc,image,0,0,0,0,width,height);
        if (mode) draw_controls(mode,methods);
        XSync(display,False);
        return millis(start,Clock::now());
    }
    std::optional<XEvent> next_event(bool wait) {
        if (!wait && !XPending(display)) return std::nullopt;
        XEvent event{};
        XNextEvent(display,&event);
        return event;
    }
    KeySym key_for_event(XEvent& event) const {
        if (event.type==ClientMessage && static_cast<Atom>(event.xclient.data.l[0])==close_atom) return XK_Escape;
        if (event.type==Expose) return XK_F5;
        return (event.type==KeyPress || event.type==KeyRelease)?XLookupKeysym(&event.xkey,0):NoSymbol;
    }
    void set_title(const char* title,bool flush=false) {
        XStoreName(display,window,title);
        if (flush) XFlush(display);
    }
    KeySym scripted_key(KeySym symbol) {
        XEvent event{};
        event.xkey.type=KeyPress;
        event.xkey.display=display;
        event.xkey.window=window;
        event.xkey.keycode=XKeysymToKeycode(display,symbol);
        XPutBackEvent(display,&event);
        auto next=next_event(true);
        return key_for_event(*next);
    }
    void verify_image() {
        XImage* captured=XGetImage(display,window,0,0,width,height,AllPlanes,ZPixmap);
        if (!captured) throw std::runtime_error("Window image readback failed");
        std::size_t differences=0;
        for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
            differences+=XGetPixel(image,x,y)!=XGetPixel(captured,x,y);
        }
        XDestroyImage(captured);
        if (differences) throw std::runtime_error("Window image differs at "+std::to_string(differences)+" pixels");
    }
};

using RGB = std::array<std::uint8_t,3>;
enum class Layer { rgb, depth, source, coverage, boundary, patches };
enum class Overlay { none, source, patches };

RGB piece_color(int piece) {
    // Odd multiplication permutes 24-bit IDs into a stable RGB palette.
    const auto value=(static_cast<std::uint32_t>(piece)+1u)*0x9e3779u;
    return {static_cast<std::uint8_t>(value>>16),static_cast<std::uint8_t>(value>>8),
            static_cast<std::uint8_t>(value)};
}

RGB source_color(int source) {
    constexpr std::array<RGB,6> palette{{{230,90,60},{45,162,224},{79,200,128},
                                        {212,147,241},{242,200,75},{57,213,208}}};
    return palette[source%palette.size()];
}

std::vector<RGB> display_layer(const Scene& scene,const Renderer& renderer,Layer layer,Overlay overlay=Overlay::none) {
    if (layer==Layer::rgb) {
        auto display=renderer.colors;
        if (overlay==Overlay::none || scene.single_view) return display;
        for (std::size_t i=0;i<display.size();++i) {
            const int point=renderer.winner[i];
            if (point<0) continue;
            const auto tint=overlay==Overlay::source?source_color(scene.source[point]):piece_color(scene.point_piece[point]);
            // Blend diagnostic color over the points visible after z-buffering.
            for (std::size_t channel=0;channel<tint.size();++channel) {
                display[i][channel]=(65*display[i][channel]+35*tint[channel]+50)/100;
            }
        }
        return display;
    }
    std::vector<RGB> display(renderer.winner.size());
    float nearest=std::numeric_limits<float>::infinity(), farthest=0;
    if (layer==Layer::depth) for (float z:renderer.depth) if (std::isfinite(z)) {
        nearest=std::min(nearest,z); farthest=std::max(farthest,z);
    }
    for (std::size_t i=0;i<display.size();++i) {
        const int p=renderer.winner[i];
        if (p<0) continue;
        if (layer==Layer::patches) {
            display[i]=scene.single_view?RGB{150,150,150}:piece_color(scene.point_piece[p]);
        }
        if (layer==Layer::coverage) display[i]={255,255,255};
        if (layer==Layer::source) display[i]=source_color(scene.source[p]);
        if (layer==Layer::depth) {
            auto value=static_cast<std::uint8_t>(30+225*(1-(renderer.depth[i]-nearest)/std::max(farthest-nearest,1e-12f)));
            display[i]={value,value,value};
        }
        if (layer==Layer::boundary) {
            display[i]=renderer.colors[i];
            const auto adjacent=[&](std::size_t j) {
                const int q=renderer.winner[j];
                return q<0 || scene.source[p]!=scene.source[q]
                    || std::abs(renderer.depth[i]-renderer.depth[j])>.05f*std::min(renderer.depth[i],renderer.depth[j]);
            };
            if ((i%scene.width && adjacent(i-1)) || (i>=static_cast<std::size_t>(scene.width) && adjacent(i-scene.width)))
                display[i]={255,210,70};
        }
    }
    return display;
}

struct ViewState {
    const std::vector<Camera>& path;
    const bool level_path;
    Camera current;
    std::size_t index=0;
    bool playing=false, alternate=false, show_overlay=true;
    Layer layer=Layer::rgb;
    Overlay overlay=Overlay::source;

    ViewState(const std::vector<Camera>& frames,bool level_path):path(frames),level_path(level_path) {
        seek(0);
    }
    void update_translation() {
        current.t=apply_matrix(current.r,current.center);
        for (auto& v:current.t) v=-v;
    }
    void move(int axis,double step) {
        for (int j=0;j<3;++j) current.center[j]+=step*current.r[axis][j];
        update_translation();
    }
    void look(double yaw_delta,double pitch_delta) {
        const auto& forward=current.r[2];
        const auto& right=current.r[0];
        const double horizontal=std::hypot(forward[0],forward[2]);
        const double heading=horizontal>1e-12?std::atan2(forward[0],forward[2]):std::atan2(-right[2],right[0]);
        constexpr double max_pitch=89.*std::numbers::pi/180.;
        const double yaw=heading+yaw_delta;
        const double pitch=std::clamp(std::atan2(forward[1],horizontal)+pitch_delta,-max_pitch,max_pitch);
        const double cy=std::cos(yaw), sy=std::sin(yaw), cp=std::cos(pitch), sp=std::sin(pitch);
        // The scene uses OpenCV coordinates: +Y is down. Keep the camera right vector in the XZ plane.
        current.r={Vec3{cy,0.,-sy},Vec3{-sp*sy,cp,-sp*cy},Vec3{cp*sy,sp,cp*cy}};
        update_translation();
    }
    void seek(std::size_t frame) {
        index=frame;
        current=path[frame];
        if (level_path) look(0.,0.);
    }
    void update(KeySym k,bool has_alternate) {
        if (k==XK_space) playing=!playing;
        if (k==XK_Right || k==XK_Left || (playing && k==NoSymbol)) {
            seek(k==XK_Left?(index+path.size()-1)%path.size():(index+1)%path.size());
        }
        if (k==XK_Home) seek(0);
        if (k==XK_Tab && has_alternate) alternate=!alternate;
        if (k==XK_o) show_overlay=!show_overlay;
        if (k==XK_c) {
            overlay=overlay==Overlay::source?Overlay::patches:Overlay::source;
            show_overlay=true;
            layer=Layer::rgb;
        }
        if (k>=XK_1 && k<=XK_6) layer=static_cast<Layer>(k-XK_1);
        if (k==XK_a || k==XK_d) move(0,k==XK_a?-.02:.02);
        if (k==XK_q || k==XK_e) move(1,k==XK_q?.02:-.02);
        if (k==XK_s || k==XK_w) move(2,k==XK_s?-.02:.02);
        if (k==XK_j || k==XK_l) look(k==XK_j?-.035:.035,0.);
        if (k==XK_i || k==XK_k) look(0.,k==XK_i?-.035:.035);
    }
};

void save_camera(const ViewState& state,const std::filesystem::path& dest) {
    std::ofstream out(dest);
    if (!out) throw std::runtime_error("Cannot save camera");
    out<<std::setprecision(17);
    auto vec=[&](Vec3 v) { out<<'['<<v[0]<<','<<v[1]<<','<<v[2]<<']'; };
    out<<"{\"frame_index\":"<<state.index<<",\"center\":";
    vec(state.current.center);
    out<<",\"K\":[";
    for (int i=0;i<3;++i) { if(i) out<<','; vec(state.current.k[i]); }
    out<<"],\"world_to_camera\":[";
    for (int i=0;i<3;++i) {
        if(i) out<<',';
        auto row=state.current.r[i];
        out<<'['<<row[0]<<','<<row[1]<<','<<row[2]<<','<<state.current.t[i]<<']';
    }
    out<<"]}\n";
}

struct GaussianOptions {
    std::string python;
    std::string bundle;
    bool start_enabled=false;
};

void interactive(const Scene& main, Renderer& renderer, bool normals, const std::filesystem::path& dest,
                 const std::filesystem::path& alternative, bool verify, bool use_bvh,
                 const std::string& scene_path,const GaussianOptions& gs) {
    std::unique_ptr<Scene> extra;
    std::unique_ptr<Renderer> other;
    if (!alternative.empty()) {
        extra=std::make_unique<Scene>(load_scene(alternative));
        if (main.width!=extra->width || main.height!=extra->height || main.cameras.size()!=extra->cameras.size())
            throw std::runtime_error("Comparison scene has a different raster or path length");
        other=std::make_unique<Renderer>(*extra,use_bvh);
    }
    Viewer viewer(main.width,main.height,true);
    ViewState state(main.cameras,!verify);
    std::unique_ptr<GaussianWorker> worker;
    std::vector<RGB> splat_rgb(static_cast<std::size_t>(main.width)*main.height);
    bool splats=false;
    std::uint32_t splat_covered=0;
    const char* methods=nullptr;
    if (other && !gs.bundle.empty()) methods="Tab: B4 / B0    G: points / 3DGS";
    else if (other) methods="Tab: B4 / B0";
    else if (!gs.bundle.empty()) methods="G: points / 3DGS";
    auto update=[&](KeySym key) {
        if (key==XK_c) {
            if (main.single_view) return;
            state.alternate=false;
            splats=false;
        }
        if (key==XK_g && !gs.bundle.empty()) {
            if (state.alternate || state.layer!=Layer::rgb) splats=true;
            else splats=!splats;
            state.alternate=false;
            state.layer=Layer::rgb;
        }
        state.update(key,static_cast<bool>(other));
    };
    auto show=[&]() {
        auto& active=state.alternate?*other:renderer;
        const auto& scene=state.alternate?*extra:main;
        if (splats && !state.alternate && state.layer==Layer::rgb) {
            try {
                if (!worker) {
                    viewer.set_title("VP5 B4 | Starting CUDA 3DGS",true);
                    worker=std::make_unique<GaussianWorker>(gs.python,scene_path,gs.bundle);
                }
                active.render(state.current,normals,false);
                std::array<double,21> camera{};
                for (int row=0;row<3;++row) {
                    std::copy(state.current.k[row].begin(),state.current.k[row].end(),camera.begin()+3*row);
                    std::copy(state.current.r[row].begin(),state.current.r[row].end(),camera.begin()+9+4*row);
                    camera[12+4*row]=state.current.t[row];
                }
                splat_covered=worker->render(camera,active.chosen,splat_rgb);
                viewer.set_title("VP5 B4 | 3DGS ON | G: points");
                viewer.present(splat_rgb,"B4 | 3DGS",methods);
                return;
            } catch (const std::exception& error) {
                if (verify) throw;
                std::cerr<<"3DGS: "<<error.what()<<'\n';
                splats=false;
                worker.reset();
            }
        }
        active.render(state.current,normals);
        viewer.set_title(state.layer==Layer::patches
            ? (scene.single_view?"VP4 B0 | Patch IDs unavailable":"VP4 B4 | Common patch colors")
            : (!gs.bundle.empty() && !state.alternate ? "VP5 B4 | Points | G: 3DGS" : "VP4 C++ point renderer"));
        const auto overlay=!scene.single_view && state.show_overlay?state.overlay:Overlay::none;
        constexpr std::array<const char*,6> layer_names{"RGB","Depth","Source cameras","Coverage","Edges","Patch IDs"};
        const char* layer_name=layer_names[static_cast<std::size_t>(state.layer)];
        if (state.layer==Layer::rgb && overlay!=Overlay::none) {
            layer_name=overlay==Overlay::source?"Source camera overlay (35%)":"Patch ID overlay (35%)";
        }
        const auto caption=std::string(scene.single_view?"B0 | ":"B4 | ")+layer_name;
        viewer.present(display_layer(scene,active,state.layer,overlay),caption.c_str(),methods);
    };
    if (verify) {
        if (!other && gs.bundle.empty()) throw std::runtime_error("view_check needs a second method or 3DGS");
        if (state.path.size()<3) throw std::runtime_error("view_check needs at least 3 camera poses");
        if (!gs.bundle.empty()) {
            auto script=[&](KeySym key) { update(viewer.scripted_key(key)); };
            auto save_rgb=[&](const std::string& name,const std::vector<RGB>& rgb) {
                std::ofstream out(dest.parent_path()/name,std::ios::binary);
                out<<"P6\n"<<main.width<<' '<<main.height<<"\n255\n";
                write_vector(out,rgb);
            };
            std::ofstream metrics(dest.parent_path()/"coverage.csv");
            if (!metrics) throw std::runtime_error("Cannot write 3DGS viewport coverage");
            metrics<<"frame,point_pixels,gaussian_alpha50_pixels,total_pixels,selected_observations,point_ms,gaussian_ms\n";
            show();
            script(XK_g); show(); viewer.verify_image(); // Warm up the persistent worker.
            if (!splats) throw std::runtime_error("3DGS keyboard toggle failed");
            script(XK_w); show(); viewer.verify_image();
            if (state.current.center==state.path.front().center)
                throw std::runtime_error("Free-camera movement with 3DGS failed");
            script(XK_g);
            script(XK_Home);
            bool different=false;
            for (std::size_t frame=0;frame<state.path.size();++frame) {
                if (frame) script(XK_Right);
                if (state.index!=frame || splats) throw std::runtime_error("3DGS navigation or point toggle failed");
                const auto start=Clock::now();
                show();
                const auto point_ms=millis(start,Clock::now());
                const auto point_pixels=std::count_if(renderer.winner.begin(),renderer.winner.end(),[](int p){return p>=0;});
                const auto point_rgb=renderer.colors;
                const auto chosen=renderer.chosen;
                script(XK_g);
                const auto begin_splats=Clock::now();
                show();
                const auto gaussian_ms=millis(begin_splats,Clock::now());
                if (!splats || chosen!=renderer.chosen) throw std::runtime_error("3DGS changed patch selection");
                different|=point_rgb!=splat_rgb;
                if (frame==0 || frame==state.path.size()/2 || frame+1==state.path.size()) {
                    viewer.verify_image();
                    const auto stem="frame_"+std::to_string(frame);
                    save_rgb(stem+"_points.ppm",point_rgb);
                    save_rgb(stem+"_3dgs.ppm",splat_rgb);
                }
                metrics<<frame<<','<<point_pixels<<','<<splat_covered<<','<<splat_rgb.size()<<','
                       <<chosen.size()-std::count(chosen.begin(),chosen.end(),invalid)<<','
                       <<point_ms<<','<<gaussian_ms<<'\n';
                script(XK_g); show();
                if (splats || point_rgb!=renderer.colors || chosen!=renderer.chosen)
                    throw std::runtime_error("Disabling 3DGS did not restore the point view");
                if (frame==0 || frame==state.path.size()/2 || frame+1==state.path.size()) viewer.verify_image();
            }
            if (!different) throw std::runtime_error("3DGS never changed the displayed raster");
            script(XK_Home);
            std::cout<<"3DGS toggle, free camera, unchanged patch selection and restored point RGB passed for "
                     <<state.path.size()<<" camera poses\n";
        }
        show(); viewer.verify_image();
        if (!main.single_view) {
            update(viewer.scripted_key(XK_6));
            if (state.layer!=Layer::patches) throw std::runtime_error("Patch color shortcut failed");
            show(); viewer.verify_image();
            auto preview=dest.parent_path()/"patch_colors.ppm";
            std::ofstream out(preview,std::ios::binary);
            out<<"P6\n"<<main.width<<' '<<main.height<<"\n255\n";
            write_vector(out,display_layer(main,renderer,state.layer));
            update(viewer.scripted_key(XK_1));
        }
        const auto first=state.current;
        for (auto key : {XK_Right,XK_w,XK_j,XK_Tab,XK_2,XK_3,XK_4,XK_5,XK_6,XK_1}) {
            update(viewer.scripted_key(key));
            show(); viewer.verify_image();
        }
        if (state.index!=1 || state.alternate!=static_cast<bool>(other) || state.layer!=Layer::rgb
                || first.center==state.current.center || first.r==state.current.r) {
            throw std::runtime_error("Viewer key sequence did not change the camera/method/layers");
        }
        save_camera(state,dest);
        update(viewer.scripted_key(XK_space));
        update(NoSymbol);
        if (state.index!=2) throw std::runtime_error("Viewer playback did not advance");
        show(); viewer.verify_image();
        std::cout<<"X11 framebuffer readback, frame navigation, translation/rotation, method and diagnostic mode switches, saved camera and playback passed\n";
        return;
    }
    if (gs.start_enabled) update(XK_g);
    show();
    constexpr std::array<KeySym,6> movement_keys{XK_w,XK_s,XK_d,XK_a,XK_q,XK_e};
    std::array<bool,movement_keys.size()> held{};
    bool mouse_look=false;
    int mouse_x=0, mouse_y=0;
    auto last_tick=Clock::now();
    const auto moving=[&] { return mouse_look && (held[0]!=held[1] || held[2]!=held[3] || held[4]!=held[5]); };
    while (true) {
        const bool was_moving=moving();
        bool redraw=false, save_requested=false;
        for (auto event=viewer.next_event(!state.playing && !was_moving); event; event=viewer.next_event(false)) {
            const auto key=viewer.key_for_event(*event);
            if (key==XK_Escape && event->type!=KeyRelease) return;
            switch (event->type) {
            case FocusOut:
            case UnmapNotify:
                mouse_look=false;
                held.fill(false);
                break;
            case ButtonPress:
                if (event->xbutton.button==Button3) {
                    mouse_look=true;
                    state.playing=false;
                    mouse_x=event->xbutton.x;
                    mouse_y=event->xbutton.y;
                }
                break;
            case ButtonRelease:
                if (event->xbutton.button==Button3) mouse_look=false;
                break;
            case MotionNotify:
                if (mouse_look) {
                    constexpr double radians_per_pixel=.003;
                    const int dx=event->xmotion.x-mouse_x, dy=event->xmotion.y-mouse_y;
                    if (dx || dy) state.look(dx*radians_per_pixel,dy*radians_per_pixel);
                    mouse_x=event->xmotion.x;
                    mouse_y=event->xmotion.y;
                    redraw|=dx!=0 || dy!=0;
                }
                break;
            case KeyPress:
            case KeyRelease: {
                const auto it=std::find(movement_keys.begin(),movement_keys.end(),key);
                const bool is_movement=it!=movement_keys.end();
                if (is_movement) held[it-movement_keys.begin()]=event->type==KeyPress;
                if (event->type==KeyPress && key!=NoSymbol && !(mouse_look && is_movement)) {
                    if (key==XK_p) save_requested=true;
                    else if (key!=XK_space || !mouse_look) {
                        update(key);
                        redraw=true;
                    }
                }
                break;
            }
            case Expose:
                redraw=true;
                break;
            }
        }
        const auto now=Clock::now();
        if (was_moving && moving()) {
            const int forward=held[0]-held[1], right=held[2]-held[3], down=held[4]-held[5];
            constexpr double move_speed=.6;
            const double seconds=std::min(.1,std::chrono::duration<double>(now-last_tick).count());
            const double step=move_speed*seconds/std::hypot(forward,right,down);
            if (forward) state.move(2,forward*step);
            if (right) state.move(0,right*step);
            if (down) state.move(1,down*step);
            redraw=true;
        }
        last_tick=now;
        if (state.playing && !redraw) {
            update(NoSymbol);
            redraw=true;
        }
        if (save_requested) save_camera(state,dest);
        if (redraw) show();
        if (moving()) std::this_thread::sleep_until(now+std::chrono::milliseconds(16));
    }
}

void known_collision() {
    Scene s{};
    s.width=s.height=s.num_pieces=1;
    s.points={{0,0,2},{0,0,1},{0,0,1}};
    s.rgb={{1,2,3},{4,5,6},{7,8,9}};
    s.source={0,0,0}; s.pixel={0,2,1}; s.centers={{0,0,0}};
    s.observations={{0,0,0,0,3,0,{0,0,1},{},{0,0,1},{0,0,2}}};
    Camera c{}; c.k=c.r={Vec3{1,0,0},Vec3{0,1,0},Vec3{0,0,1}};
    Renderer renderer(s); renderer.render(c,true);
    if (renderer.depth[0]!=1 || renderer.winner[0]!=2 || renderer.colors[0]!=s.rgb[2]) {
        throw std::runtime_error("C++ z-buffer depth and source tie test failed");
    }
}

enum class Mode { validate, bench, view, screen_bench, view_check, check_index };
int main_impl(int argc,char** argv) {
    if (argc<4) {
        throw std::runtime_error("usage: vp4_renderer scene.bin validate|bench|view|view_check|screen_bench|check_index|stream_selection output "
            "[--no-normals] [--linear-scan] [--compare scene.bin] "
            "[--gaussian-python python --gaussian-data gaussians.npz [--gaussians-on]]");
    }
    known_collision();
    auto s=load_scene(argv[1]);
    std::string mode_text=argv[2];
    bool normals=true,use_bvh=true;
    std::filesystem::path alternative;
    GaussianOptions gs;
    for (int i=4;i<argc;++i) {
        const std::string option=argv[i];
        if (option=="--no-normals") normals=false;
        else if (option=="--linear-scan") use_bvh=false;
        else if (option=="--compare" && i+1<argc) alternative=argv[++i];
        else if (option=="--gaussian-python" && i+1<argc) gs.python=argv[++i];
        else if (option=="--gaussian-data" && i+1<argc) gs.bundle=argv[++i];
        else if (option=="--gaussians-on") gs.start_enabled=true;
        else throw std::runtime_error("Unknown option: "+option);
    }
    // One binary Camera per request. Return the observation per piece followed by the point per pixel.
    if (mode_text=="stream_selection") {
        if (s.single_view || !gs.bundle.empty() || !alternative.empty() || gs.start_enabled || !gs.python.empty())
            throw std::runtime_error("stream_selection requires a B4 point scene");
        Renderer renderer(s,use_bvh);
        while (std::cin.peek()!=std::char_traits<char>::eof()) {
            const auto camera=read<Camera>(std::cin);
            renderer.render(camera,normals);
            write_vector(std::cout,renderer.chosen);
            write_vector(std::cout,renderer.winner);
            std::cout.flush();
        }
        return 0;
    }
    Mode mode=Mode::validate;
    if (mode_text=="bench") mode=Mode::bench;
    else if (mode_text=="view") mode=Mode::view;
    else if (mode_text=="view_check") mode=Mode::view_check;
    else if (mode_text=="screen_bench") mode=Mode::screen_bench;
    else if (mode_text=="check_index") mode=Mode::check_index;
    else if (mode_text!="validate") throw std::runtime_error("Unknown run mode");
    if (gs.bundle.empty()!=gs.python.empty() || (gs.start_enabled && gs.bundle.empty()))
        throw std::runtime_error("3DGS requires both --gaussian-python and --gaussian-data");
    if (!gs.bundle.empty() && (s.single_view || (mode!=Mode::view && mode!=Mode::view_check)))
        throw std::runtime_error("3DGS requires the B4 patch scene with view or view_check");
    if (gs.start_enabled && mode!=Mode::view)
        throw std::runtime_error("--gaussians-on is only available with view");
    Renderer renderer(s,use_bvh);
    if (mode==Mode::view || mode==Mode::view_check) {
        interactive(s,renderer,normals,argv[3],alternative,mode==Mode::view_check,use_bvh,argv[1],gs);
        return 0;
    }
    std::filesystem::path output=argv[3];
    if (mode==Mode::check_index) {
        Renderer linear(s,false), spatial(s,true);
        for (std::size_t i=0;i<s.cameras.size();++i) {
            const auto a=linear.render(s.cameras[i],normals);
            const auto b=spatial.render(s.cameras[i],normals);
            if (a.submitted!=b.submitted || linear.chosen!=spatial.chosen || linear.winner!=spatial.winner
                    || linear.colors!=spatial.colors ||
                    std::memcmp(linear.depth.data(),spatial.depth.data(),linear.depth.size()*sizeof(float))) {
                throw std::runtime_error("BVH altered selection or raster outputs at frame "+std::to_string(i));
            }
        }
        std::ofstream certificate(output);
        if (!certificate) throw std::runtime_error("Cannot write index parity certificate");
        certificate<<s.cameras.size()<<" frames: observations, submission counts, winners, RGB and float depth are identical\n";
        return 0;
    }
    const bool check=mode==Mode::validate;
    std::ofstream csv(output.string()+".csv");
    if (!csv) throw std::runtime_error("Could not create CSV");
    csv<<"repeat,frame,visibility_ms,selection_ms,draw_ms,presentation_ms,total_ms,submitted,box_tests,visited_observations\n";
    std::unique_ptr<Viewer> viewer;
    if (mode==Mode::screen_bench) viewer=std::make_unique<Viewer>(s.width,s.height);
    if (!check) {
        for (const auto& c:s.cameras) {
            renderer.render(c,normals);
            if (viewer) viewer->present(renderer.colors);
        }
    }
    for (int rep=0;rep<(check?1:5);++rep) {
        for (std::size_t i=0;i<s.cameras.size();++i) {
            const auto t=renderer.render(s.cameras[i],normals);
            const double presented=viewer?viewer->present(renderer.colors):0.;
            csv<<rep<<','<<i<<','<<t.visibility<<','<<t.selection<<','<<t.draw<<','<<presented<<','
               <<t.visibility+t.selection+t.draw+presented<<','<<t.submitted<<','
               <<t.box_tests<<','<<t.visited_observations<<'\n';
            if (check) renderer.save(output.string()+"_"+std::to_string(i)+".bin");
            if (viewer) while (viewer->next_event(false)) {}
        }
    }
    return 0;
}
}
int main(int argc,char** argv) {
    try { return main_impl(argc,argv); }
    catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
