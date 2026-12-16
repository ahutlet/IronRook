// The GPU core's search as a UCI engine on the CPU, so it can play the Rust
// engine in ironrook-match (gate 3: search quality at equal node counts).
//   g++ -O2 -std=c++17 -ffp-contract=off -o gpucore gpu/cpu/uci.cpp
//   ./gpucore nets/TF16-1024.nnue
#include "../core/net_host.h"
#include "../core/search.h"
#include <iostream>
#include <memory>
#include <sstream>

static Tables T;
const Tables *DEBUG_T = &T;
static HostNet NET;

int main(int argc, char **argv) {
    build_tables(T);
    std::string err;
    if (argc < 2 || !load_net(argv[1], NET, err)) {
        fprintf(stderr, "usage: gpucore <net>: %s\n", err.c_str());
        return 1;
    }
    NetW W = host_weights(NET);
    std::unique_ptr<Game> g(new Game());
    std::unique_ptr<SharedHist> sh(new SharedHist());
    clear_game_tables(*g);
    Position pos;
    std::vector<u64> keys;  // positions before `pos`
    from_fen(T, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", pos);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci") {
            std::cout << "id name IronRook-gpucore\nid author the IronRook authors\nuciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            clear_game_tables(*g);
            sh.reset(new SharedHist());
        } else if (cmd == "position") {
            std::string w, fen;
            in >> w;
            if (w == "startpos") {
                fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
                in >> w;
            } else {
                while (in >> w && w != "moves") fen += (fen.empty() ? "" : " ") + w;
            }
            from_fen(T, fen, pos);
            keys.clear();
            if (w == "moves") {
                while (in >> w) {
                    Move l[MAX_MOVES];
                    int n = generate(T, pos, l, false);
                    for (int i = 0; i < n; i++)
                        if (move_uci(l[i]) == w) {
                            keys.push_back(pos.hash);
                            make_move(T, pos, l[i]);
                            break;
                        }
                }
            }
        } else if (cmd == "go") {
            u32 nodes = 5000;
            std::string w;
            while (in >> w)
                if (w == "nodes") in >> nodes;
            size_t k0 = keys.size() > HIST_KEYS ? keys.size() - HIST_KEYS : 0;
            g->hist_n = (int)(keys.size() - k0);
            for (size_t i = k0; i < keys.size(); i++) g->hist_keys[i - k0] = keys[i];
            search_start(T, NET.c, *g, pos, nodes, nodes);
            search_run_sync(T, NET.c, W, *g, *sh);
            std::cout << "info depth " << g->s.depth << " score cp " << g->s.best_score << " nodes " << g->s.nodes << "\n";
            std::cout << "bestmove " << move_uci(g->s.best_move) << std::endl;
#ifdef DEBUG_SEARCH
            fprintf(stderr, "debug: %ld network results checked against full rebuilds\n", debug_checked);
#endif
        } else if (cmd == "quit") {
            break;
        }
    }
    return 0;
}
