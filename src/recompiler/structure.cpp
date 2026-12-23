#include "recompiler/structure.hpp"

#include <algorithm>

namespace wasmnx::recompiler {

namespace {

class LayoutBuilder {
public:
    explicit LayoutBuilder(ControlLayout& out)
        : out_(out), region_(out.succ.size(), 0), index_(out.succ.size(), 0), component_(out.succ.size(), 0) {}

    // Places the nodes of a region that is entered at `header` only. Edges back to it are left to the
    // loop scope of the caller.
    void Place(const std::vector<u32>& nodes, u32 header) {
        const u32 region = region_[header];
        const auto components = Components(nodes, header, region);

        std::vector<std::vector<u32>> entries(components.size());
        std::vector<u8> has_self_loop(components.size(), 0);
        for (u32 node : nodes) {
            if (index_[node] == 0) continue;
            for (u32 next : out_.succ[node]) {
                if (region_[next] != region || next == header) continue;
                if (component_[next] != component_[node]) {
                    auto& list = entries[component_[next]];
                    if (std::find(list.begin(), list.end(), next) == list.end()) list.push_back(next);
                } else if (next == node) {
                    has_self_loop[component_[node]] = 1;
                }
            }
        }
        for (u32 node : nodes) index_[node] = 0;

        // Tarjan finds a component after everything it leads to, so the reverse is a topological order
        for (size_t c = components.size(); c-- > 0;) {
            const auto& members = components[c];
            if (members.size() == 1 && !has_self_loop[c]) {
                out_.order.push_back(members[0]);
                continue;
            }
            PlaceLoop(nodes, members, entries[c]);
        }
    }

    u32 NewRegion() { return ++last_region_; }
    void SetRegion(u32 node, u32 region) { region_[node] = region; }

private:
    void PlaceLoop(const std::vector<u32>& outer, std::vector<u32> members, std::vector<u32> entries) {
        u32 header = entries[0];
        if (entries.size() > 1) {
            header = static_cast<u32>(out_.succ.size());
            for (u32 node : outer) {  // Includes the members
                for (u32& next : out_.succ[node]) {
                    if (std::find(entries.begin(), entries.end(), next) != entries.end()) next = header;
                }
            }
            for (u32 entry : entries) out_.routers[entry].push_back(header);
            out_.succ.push_back(std::move(entries));
            region_.push_back(0);
            index_.push_back(0);
            component_.push_back(0);
            members.push_back(header);
        }
        const u32 region = NewRegion();
        for (u32 node : members) region_[node] = region;
        const u32 begin = static_cast<u32>(out_.order.size());
        Place(members, header);
        out_.scopes.push_back({begin, static_cast<u32>(out_.order.size()), header, true});
    }

    // Tarjan's algorithm with an explicit stack, since functions can have a thousand blocks in a row
    std::vector<std::vector<u32>> Components(const std::vector<u32>& nodes, u32 header, u32 region) {
        std::vector<std::vector<u32>> components;
        std::vector<u32> open;
        struct Frame {
            u32 node;
            u32 low;
            size_t next;
        };
        std::vector<Frame> frames;
        for (u32 node : nodes) {
            index_[node] = 0;
            component_[node] = ControlLayout::kNone;
        }
        u32 counter = 0;
        auto enter = [&](u32 node) {
            index_[node] = ++counter;
            open.push_back(node);
            frames.push_back({node, counter, 0});
        };
        enter(header);
        while (!frames.empty()) {
            Frame& frame = frames.back();
            const u32 node = frame.node;
            if (frame.next < out_.succ[node].size()) {
                const u32 next = out_.succ[node][frame.next++];
                if (region_[next] != region || next == header) continue;
                if (index_[next] == 0) {
                    enter(next);
                } else if (component_[next] == ControlLayout::kNone) {
                    frame.low = std::min(frame.low, index_[next]);
                }
                continue;
            }
            const u32 low = frame.low;
            frames.pop_back();
            if (!frames.empty()) frames.back().low = std::min(frames.back().low, low);
            if (low != index_[node]) continue;
            std::vector<u32> members;
            u32 member = 0;
            do {
                member = open.back();
                open.pop_back();
                component_[member] = static_cast<u32>(components.size());
                members.push_back(member);
            } while (member != node);
            components.push_back(std::move(members));
        }
        return components;
    }

    ControlLayout& out_;
    std::vector<u32> region_;
    std::vector<u32> index_;      // Visit order of the running Components() call, 0 if not visited
    std::vector<u32> component_;
    u32 last_region_ = 0;
};

// Adds a `block` that ends right before every position that a forward branch goes to
void AddForwardScopes(ControlLayout& out, std::span<const u8> explicit_jumps) {
    const u32 count = static_cast<u32>(out.order.size());
    std::vector<u32> first_source(count, ControlLayout::kNone);
    for (u32 pos = 0; pos < count; ++pos) {
        const u32 node = out.order[pos];
        const bool all_explicit = node >= out.num_blocks || explicit_jumps[node];
        for (u32 next : out.succ[node]) {
            const u32 to = out.position[next];
            if (to <= pos || (to == pos + 1 && !all_explicit)) continue;
            first_source[to] = std::min(first_source[to], pos);
        }
    }

    // Innermost loop around each position. Loops were added inner ones first.
    const size_t num_loops = out.scopes.size();
    std::vector<u32> loop_at(count, ControlLayout::kNone);
    std::vector<u32> loop_parent(num_loops, ControlLayout::kNone);
    for (size_t i = num_loops; i-- > 0;) {
        const auto& loop = out.scopes[i];
        loop_parent[i] = loop_at[loop.begin];
        std::fill(loop_at.begin() + loop.begin, loop_at.begin() + loop.end, static_cast<u32>(i));
    }

    std::vector<u32> cover(count);  // Start of the outermost block that spans the gap before a position
    for (u32 pos = 0; pos < count; ++pos) cover[pos] = pos;
    for (u32 to = 0; to < count; ++to) {
        u32 begin = first_source[to];
        if (begin == ControlLayout::kNone) continue;
        // Start earlier rather than cut through a loop or another block
        while (true) {
            u32 start = cover[begin];
            for (u32 loop = loop_at[start]; loop != ControlLayout::kNone && out.scopes[loop].end <= to;
                 loop = loop_parent[loop]) {
                start = out.scopes[loop].begin;
            }
            if (start == begin) break;
            begin = start;
        }
        for (u32 pos = begin + 1; pos < to; ++pos) cover[pos] = std::min(cover[pos], begin);
        out.scopes.push_back({begin, to, out.order[to], false});
    }
    std::sort(out.scopes.begin(), out.scopes.end(), [](const auto& a, const auto& b) {
        if (a.begin != b.begin) return a.begin < b.begin;
        if (a.end != b.end) return a.end > b.end;
        return !a.is_loop && b.is_loop;
    });
}

}  // namespace

u32 ControlLayout::Route(u32 from, u32 block) const {
    const auto& path = routers[block];
    const auto here = std::find(path.begin(), path.end(), from);
    const auto next = here == path.end() ? path.begin() : here + 1;
    return next == path.end() ? block : *next;
}

ControlLayout BuildControlLayout(std::vector<std::vector<u32>> succ, std::span<const u8> explicit_jumps) {
    ControlLayout out;
    out.num_blocks = static_cast<u32>(succ.size());
    out.succ = std::move(succ);
    out.routers.resize(out.num_blocks);

    std::vector<u32> all(out.num_blocks);
    for (u32 i = 0; i < out.num_blocks; ++i) all[i] = i;
    LayoutBuilder builder(out);
    // The function entry is one more way into block 0, so a branch back to it makes a loop as well
    const bool entry_loops = std::any_of(out.succ.begin(), out.succ.end(), [](const auto& list) {
        return std::find(list.begin(), list.end(), 0u) != list.end();
    });
    builder.Place(all, 0);
    if (entry_loops) out.scopes.push_back({0, static_cast<u32>(out.order.size()), 0, true});

    out.position.assign(out.succ.size(), ControlLayout::kNone);
    for (u32 pos = 0; pos < out.order.size(); ++pos) out.position[out.order[pos]] = pos;
    // Drop what unreachable blocks jump to
    for (u32 node = 0; node < out.succ.size(); ++node) {
        if (out.position[node] == ControlLayout::kNone) out.succ[node].clear();
    }
    AddForwardScopes(out, explicit_jumps);
    return out;
}

}  // namespace wasmnx::recompiler
