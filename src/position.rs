//! The board: bitboards plus a mailbox, made by copy (`make` on a clone).

use crate::attacks::*;
use crate::types::*;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

pub const WK: u8 = 1;
pub const WQ: u8 = 2;
pub const BK: u8 = 4;
pub const BQ: u8 = 8;

/// Castling rights that survive a move touching each square.
static CASTLE_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] = 15 & !WQ;
    m[4] = 15 & !(WK | WQ);
    m[7] = 15 & !WK;
    m[56] = 15 & !BQ;
    m[60] = 15 & !(BK | BQ);
    m[63] = 15 & !BK;
    m
};

pub struct Zobrist {
    pub piece: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep: [u64; 8],
    pub side: u64,
}

const fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn zobrist_keys() -> Zobrist {
    let mut s = 0x4859_5045_5244_4C58u64; // "HYPERDLX"
    let mut z = Zobrist { piece: [[0; 64]; 12], castling: [0; 16], ep: [0; 8], side: 0 };
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            z.piece[p][sq] = splitmix(&mut s);
            sq += 1;
        }
        p += 1;
    }
    // Castling keys are XORs of one key per right, so any subset hashes consistently.
    let rights = [splitmix(&mut s), splitmix(&mut s), splitmix(&mut s), splitmix(&mut s)];
    let mut c = 0;
    while c < 16 {
        let mut k = 0u64;
        let mut i = 0;
        while i < 4 {
            if c & (1 << i) != 0 {
                k ^= rights[i];
            }
            i += 1;
        }
        z.castling[c] = k;
        c += 1;
    }
    let mut f = 0;
    while f < 8 {
        z.ep[f] = splitmix(&mut s);
        f += 1;
    }
    z.side = splitmix(&mut s);
    z
}

pub static ZOBRIST: Zobrist = zobrist_keys();

#[derive(Clone)]
pub struct Position {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub board: [u8; 64],
    pub stm: usize,
    pub castling: u8,
    /// En-passant square, set only when a pawn can actually capture there.
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    /// Zobrist key of the pawns alone (for pawn-structure correction history).
    pub pawn_hash: u64,
    /// Zobrist keys of each side's pieces other than pawns (for correction history).
    pub np_hash: [u64; 2],
    /// Zobrist key of the knights and bishops of both sides (for correction history).
    pub minor_hash: u64,
    /// Enemy pieces giving check to the side to move.
    pub checkers: u64,
    /// The side to move's pieces pinned to its own king.
    pub pinned: u64,
}

/// Per-position data for fast check detection (`Position::check_info`).
pub struct CheckInfo {
    /// Squares from which each piece type of the side to move gives check.
    pub squares: [u64; 6],
    /// The side to move's pieces that alone block one of its sliders from the enemy king.
    pub blockers: u64,
    /// The enemy king.
    pub ksq: usize,
}

impl Default for Position {
    fn default() -> Self {
        Position::from_fen(START_FEN).unwrap()
    }
}

impl Position {
    fn empty() -> Position {
        Position {
            pieces: [0; 6],
            colors: [0; 2],
            board: [NO_PIECE; 64],
            stm: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
            np_hash: [0; 2],
            minor_hash: 0,
            checkers: 0,
            pinned: 0,
        }
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let mut pos = Position::empty();
        let mut parts = fen.split_whitespace();
        let placement = parts.next().ok_or("empty FEN")?;
        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("FEN needs 8 ranks: {fen}"));
        }
        for (i, row) in ranks.iter().enumerate() {
            let r = 7 - i;
            let mut f = 0usize;
            for c in row.bytes() {
                if c.is_ascii_digit() {
                    f += (c - b'0') as usize;
                } else {
                    let idx = PIECE_CHARS.iter().position(|&p| p == c).ok_or(format!("bad piece '{}'", c as char))?;
                    if f > 7 {
                        return Err(format!("rank too long: {row}"));
                    }
                    pos.put(r * 8 + f, idx_to_piece(idx));
                    f += 1;
                }
            }
            if f != 8 {
                return Err(format!("rank {row} does not have 8 files"));
            }
        }
        pos.stm = match parts.next().unwrap_or("w") {
            "w" => WHITE,
            "b" => BLACK,
            s => return Err(format!("bad side '{s}'")),
        };
        for c in parts.next().unwrap_or("-").bytes() {
            pos.castling |= match c {
                b'K' => WK,
                b'Q' => WQ,
                b'k' => BK,
                b'q' => BQ,
                b'-' => 0,
                _ => return Err(format!("bad castling '{}'", c as char)),
            };
        }
        // Drop rights the pieces no longer support (keeps hashing and movegen honest).
        let w = |sq: usize, p: u8| pos.board[sq] == p;
        let mut c = pos.castling;
        if !w(4, make_piece(WHITE, KING)) {
            c &= !(WK | WQ);
        }
        if !w(7, make_piece(WHITE, ROOK)) {
            c &= !WK;
        }
        if !w(0, make_piece(WHITE, ROOK)) {
            c &= !WQ;
        }
        if !w(60, make_piece(BLACK, KING)) {
            c &= !(BK | BQ);
        }
        if !w(63, make_piece(BLACK, ROOK)) {
            c &= !BK;
        }
        if !w(56, make_piece(BLACK, ROOK)) {
            c &= !BQ;
        }
        pos.castling = c;
        pos.hash ^= ZOBRIST.castling[c as usize];

        let ep = parts.next().unwrap_or("-");
        if ep != "-" {
            let sq = parse_square(ep).ok_or(format!("bad ep square '{ep}'"))?;
            let us = pos.stm;
            // Recorded (and hashed) only when a legal capture exists, as after
            // a double push; checked once the pieces and side are known below.
            // Ignored unless the opponent's pawn can just have passed it: on
            // the right rank, with that pawn beyond it and nothing on it or
            // where the pawn came from.
            let (rank, pushed) = if us == WHITE { (5, sq.wrapping_sub(8)) } else { (2, sq + 8) };
            if sq / 8 == rank
                && pos.board[pushed] == make_piece(us ^ 1, PAWN)
                && pos.board[sq] == NO_PIECE
                && pos.board[sq ^ 24] == NO_PIECE
                && PAWN_ATTACKS[us ^ 1][sq] & pos.pieces_of(us, PAWN) != 0
            {
                pos.ep = sq as u8;
            }
        }
        pos.halfmove = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        pos.fullmove = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
        if pos.stm == BLACK {
            pos.hash ^= ZOBRIST.side;
        }
        if (pos.pieces[KING] & pos.colors[WHITE]).count_ones() != 1
            || (pos.pieces[KING] & pos.colors[BLACK]).count_ones() != 1
        {
            return Err("each side needs exactly one king".into());
        }
        if pos.pieces[PAWN] & 0xFF00_0000_0000_00FF != 0 {
            return Err("pawns on the first or last rank".into());
        }
        // More than this no game can reach, and the move list (256 moves) and
        // the nets (32 pieces) rely on it.
        for c in [WHITE, BLACK] {
            let n = |t: usize| pos.pieces_of(c, t).count_ones();
            let promoted = n(KNIGHT).saturating_sub(2) + n(BISHOP).saturating_sub(2) + n(ROOK).saturating_sub(2) + n(QUEEN).saturating_sub(1);
            if pos.colors[c].count_ones() > 16 || n(PAWN) + promoted > 8 {
                return Err(format!("{} has more pieces than a game can give", ["white", "black"][c]));
            }
        }
        // A position where the side to move could take the king never arises
        // in a game, and the search assumes it can't.
        if pos.attacked_by(pos.king_sq(pos.stm ^ 1), pos.stm, pos.occ()) {
            return Err("the side not to move is in check".into());
        }
        if pos.ep != NO_SQ {
            if pos.ep_capture_legal(pos.ep as usize) {
                pos.hash ^= ZOBRIST.ep[file_of(pos.ep as usize)];
            } else {
                pos.ep = NO_SQ;
            }
        }
        pos.update_check_info();
        Ok(pos)
    }

    /// A position from its pieces, side to move and fifty-move counter (no
    /// castling or en passant), as training records store it. Each side
    /// needs exactly one king.
    pub fn from_pieces(squares: &[(usize, u8)], stm: usize, halfmove: u16) -> Position {
        let mut pos = Position::empty();
        for &(sq, p) in squares {
            pos.put(sq, p);
        }
        pos.stm = stm;
        pos.halfmove = halfmove;
        if stm == BLACK {
            pos.hash ^= ZOBRIST.side;
        }
        assert!((pos.pieces[KING] & pos.colors[WHITE]).count_ones() == 1 && (pos.pieces[KING] & pos.colors[BLACK]).count_ones() == 1, "each side needs exactly one king");
        pos.update_check_info();
        pos
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let p = self.board[r * 8 + f];
                if p == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(piece_char(p));
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        }
        for (bit, ch) in [(WK, 'K'), (WQ, 'Q'), (BK, 'k'), (BQ, 'q')] {
            if self.castling & bit != 0 {
                s.push(ch);
            }
        }
        s.push(' ');
        if self.ep == NO_SQ {
            s.push('-');
        } else {
            s.push_str(&square_name(self.ep as usize));
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[WHITE] | self.colors[BLACK]
    }

    #[inline(always)]
    pub fn pieces_of(&self, color: usize, pt: usize) -> u64 {
        self.pieces[pt] & self.colors[color]
    }

    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        lsb(self.pieces[KING] & self.colors[color])
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }

    #[inline(always)]
    fn put(&mut self, sq: usize, p: u8) {
        let b = bb(sq);
        self.pieces[piece_type(p)] |= b;
        self.colors[piece_color(p)] |= b;
        self.board[sq] = p;
        self.hash ^= ZOBRIST.piece[p as usize][sq];
        if piece_type(p) == PAWN {
            self.pawn_hash ^= ZOBRIST.piece[p as usize][sq];
        } else {
            self.np_hash[piece_color(p)] ^= ZOBRIST.piece[p as usize][sq];
            if piece_type(p) == KNIGHT || piece_type(p) == BISHOP {
                self.minor_hash ^= ZOBRIST.piece[p as usize][sq];
            }
        }
    }

    #[inline(always)]
    fn remove(&mut self, sq: usize) -> u8 {
        let p = self.board[sq];
        let b = bb(sq);
        self.pieces[piece_type(p)] ^= b;
        self.colors[piece_color(p)] ^= b;
        self.board[sq] = NO_PIECE;
        self.hash ^= ZOBRIST.piece[p as usize][sq];
        if piece_type(p) == PAWN {
            self.pawn_hash ^= ZOBRIST.piece[p as usize][sq];
        } else {
            self.np_hash[piece_color(p)] ^= ZOBRIST.piece[p as usize][sq];
            if piece_type(p) == KNIGHT || piece_type(p) == BISHOP {
                self.minor_hash ^= ZOBRIST.piece[p as usize][sq];
            }
        }
        p
    }

    /// Every piece of either colour attacking `sq` given occupancy `occ`.
    #[inline]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        (PAWN_ATTACKS[WHITE][sq] & self.pieces_of(BLACK, PAWN))
            | (PAWN_ATTACKS[BLACK][sq] & self.pieces_of(WHITE, PAWN))
            | (KNIGHT_ATTACKS[sq] & self.pieces[KNIGHT])
            | (KING_ATTACKS[sq] & self.pieces[KING])
            | (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    /// Whether `by` attacks `sq` given occupancy `occ`.
    #[inline]
    pub fn attacked_by(&self, sq: usize, by: usize, occ: u64) -> bool {
        let them = self.colors[by];
        (KNIGHT_ATTACKS[sq] & self.pieces[KNIGHT] & them) != 0
            || (PAWN_ATTACKS[by ^ 1][sq] & self.pieces[PAWN] & them) != 0
            || (KING_ATTACKS[sq] & self.pieces[KING] & them) != 0
            || (bishop_attacks(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them) != 0
            || (rook_attacks(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & them) != 0
    }

    fn update_check_info(&mut self) {
        let us = self.stm;
        let them = us ^ 1;
        let k = self.king_sq(us);
        let occ = self.occ();
        self.checkers = self.attackers_to(k, occ) & self.colors[them];
        let mut pinned = 0u64;
        let mut snipers = ((rook_attacks(k, 0) & (self.pieces[ROOK] | self.pieces[QUEEN]))
            | (bishop_attacks(k, 0) & (self.pieces[BISHOP] | self.pieces[QUEEN])))
            & self.colors[them];
        while snipers != 0 {
            let s = pop_lsb(&mut snipers);
            let b = between(k, s) & occ;
            if b.count_ones() == 1 {
                pinned |= b & self.colors[us];
            }
        }
        self.pinned = pinned;
    }

    /// The hash key after `m` without making it, for prefetching the child's
    /// hash entry early. Ignores the child's en-passant square (hashed only
    /// when a legal en-passant capture exists), so it can differ from the
    /// real key after a double push: then the prefetch only misses.
    #[inline]
    pub fn key_after(&self, m: Move) -> u64 {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let p = self.board[from];
        let z = &ZOBRIST.piece;
        let mut h = self.hash ^ ZOBRIST.side;
        if self.ep != NO_SQ {
            h ^= ZOBRIST.ep[file_of(self.ep as usize)];
        }
        if m.is_capture() {
            let cap_sq = if flag == Move::EP { to ^ 8 } else { to };
            h ^= z[self.board[cap_sq] as usize][cap_sq];
        }
        let placed = if m.is_promo() { make_piece(self.stm, m.promo_piece()) } else { p };
        h ^= z[p as usize][from] ^ z[placed as usize][to];
        if flag == Move::KING_CASTLE {
            let r = self.board[to + 1] as usize;
            h ^= z[r][to + 1] ^ z[r][to - 1];
        } else if flag == Move::QUEEN_CASTLE {
            let r = self.board[to - 2] as usize;
            h ^= z[r][to - 2] ^ z[r][to + 1];
        }
        let c = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if c != self.castling {
            h ^= ZOBRIST.castling[self.castling as usize] ^ ZOBRIST.castling[c as usize];
        }
        h
    }

    /// The fifty-move counter after `m`.
    #[inline]
    pub fn halfmove_after(&self, m: Move) -> u16 {
        if m.is_capture() || piece_type(self.board[m.from()]) == PAWN { 0 } else { self.halfmove + 1 }
    }

    /// Plays a legal move.
    #[inline]
    pub fn make(&mut self, m: Move) {
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let us = self.stm;
        let them = us ^ 1;
        let p = self.board[from];
        let mut ep_candidate = NO_SQ as usize;

        self.hash ^= ZOBRIST.side;
        if self.ep != NO_SQ {
            self.hash ^= ZOBRIST.ep[file_of(self.ep as usize)];
            self.ep = NO_SQ;
        }
        self.halfmove += 1;

        if m.is_capture() {
            let cap_sq = if flag == Move::EP { to ^ 8 } else { to };
            self.remove(cap_sq);
            self.halfmove = 0;
        }
        self.remove(from);
        let placed = if m.is_promo() { make_piece(us, m.promo_piece()) } else { p };
        self.put(to, placed);

        if piece_type(p) == PAWN {
            self.halfmove = 0;
            if flag == Move::DOUBLE_PUSH {
                let ep = (from + to) / 2;
                if PAWN_ATTACKS[us][ep] & self.pieces_of(them, PAWN) != 0 {
                    ep_candidate = ep;
                }
            }
        } else if flag == Move::KING_CASTLE {
            let r = self.remove(to + 1);
            self.put(to - 1, r);
        } else if flag == Move::QUEEN_CASTLE {
            let r = self.remove(to - 2);
            self.put(to + 1, r);
        }

        let c = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if c != self.castling {
            self.hash ^= ZOBRIST.castling[self.castling as usize] ^ ZOBRIST.castling[c as usize];
            self.castling = c;
        }
        if us == BLACK {
            self.fullmove += 1;
        }
        self.stm = them;
        if ep_candidate != NO_SQ as usize && self.ep_capture_legal(ep_candidate) {
            self.ep = ep_candidate as u8;
            self.hash ^= ZOBRIST.ep[file_of(ep_candidate)];
        }
        self.update_check_info();
    }

    /// Whether the side to move has a legal en-passant capture onto `ep`.
    /// The square is hashed only then, so a double push next to a pinned (or
    /// otherwise unable) pawn gives the same key as any other route to the
    /// position (review 2026-12-07: k3r3/3p4/8/4P3/8/8/8/4K3 b, d7d5).
    fn ep_capture_legal(&self, ep: usize) -> bool {
        let us = self.stm;
        let them = us ^ 1;
        let cap = ep ^ 8;
        let k = self.king_sq(us);
        let mut froms = PAWN_ATTACKS[them][ep] & self.pieces_of(us, PAWN);
        while froms != 0 {
            let from = pop_lsb(&mut froms);
            let occ = (self.occ() ^ bb(from) ^ bb(cap)) | bb(ep);
            let attackers = self.attackers_to(k, occ) & self.colors[them] & !bb(cap);
            if attackers == 0 {
                return true;
            }
        }
        false
    }

    /// Passes the move (null-move pruning). Never call while in check. The
    /// fifty-move clock is left alone: a pass is not a move.
    pub fn make_null(&mut self) {
        self.hash ^= ZOBRIST.side;
        if self.ep != NO_SQ {
            self.hash ^= ZOBRIST.ep[file_of(self.ep as usize)];
            self.ep = NO_SQ;
        }
        self.stm ^= 1;
        self.update_check_info();
    }

    /// Whether the legal move `m` puts the opponent in check. Exact: direct
    /// and discovered checks from the attack tables; promotions, castling and
    /// en passant are played out.
    pub fn gives_check(&self, m: Move) -> bool {
        if m.is_promo() || m.is_castle() || m.is_ep() {
            let mut c = self.clone();
            c.make(m);
            return c.in_check();
        }
        let us = self.stm;
        let ksq = self.king_sq(us ^ 1);
        let (from, to) = (m.from(), m.to());
        let occ = (self.occ() ^ bb(from)) | bb(to);
        let king = bb(ksq);
        let direct = match piece_type(self.board[from]) {
            PAWN => PAWN_ATTACKS[us][to] & king,
            KNIGHT => KNIGHT_ATTACKS[to] & king,
            BISHOP => bishop_attacks(to, occ) & king,
            ROOK => rook_attacks(to, occ) & king,
            QUEEN => queen_attacks(to, occ) & king,
            _ => 0,
        };
        if direct != 0 {
            return true;
        }
        let ours = self.colors[us] & !bb(from);
        let bq = (self.pieces[BISHOP] | self.pieces[QUEEN]) & ours;
        let rq = (self.pieces[ROOK] | self.pieces[QUEEN]) & ours;
        (bishop_attacks(ksq, occ) & bq) | (rook_attacks(ksq, occ) & rq) != 0
    }

    /// What `gives_check_fast` needs, worked out once for a position.
    pub fn check_info(&self) -> CheckInfo {
        let us = self.stm;
        let ksq = self.king_sq(us ^ 1);
        let occ = self.occ();
        let (b, r) = (bishop_attacks(ksq, occ), rook_attacks(ksq, occ));
        let mut squares = [0u64; 6];
        squares[PAWN] = PAWN_ATTACKS[us ^ 1][ksq];
        squares[KNIGHT] = KNIGHT_ATTACKS[ksq];
        squares[BISHOP] = b;
        squares[ROOK] = r;
        squares[QUEEN] = b | r;
        // Our pieces standing alone between one of our sliders and their king.
        let mut blockers = 0u64;
        let mut snipers = ((rook_attacks(ksq, 0) & (self.pieces[ROOK] | self.pieces[QUEEN]))
            | (bishop_attacks(ksq, 0) & (self.pieces[BISHOP] | self.pieces[QUEEN])))
            & self.colors[us];
        while snipers != 0 {
            let s = pop_lsb(&mut snipers);
            let b = between(ksq, s) & occ;
            if b.count_ones() == 1 && b & self.colors[us] != 0 {
                blockers |= b;
            }
        }
        CheckInfo { squares, blockers, ksq }
    }

    /// Same answer as `gives_check`, faster when many moves of one position
    /// are asked about. A piece checks directly from `squares[its type]`
    /// (worked out with the current occupancy, which is exact: a slider that
    /// opened its own line by moving along it would already have been giving
    /// check), and a move discovers check when it takes a lone blocker off
    /// the line to the king.
    #[inline]
    pub fn gives_check_fast(&self, m: Move, ci: &CheckInfo) -> bool {
        if m.is_promo() || m.is_castle() || m.is_ep() {
            return self.gives_check(m);
        }
        let (from, to) = (m.from(), m.to());
        let pt = piece_type(self.board[from]);
        ci.squares[pt] & bb(to) != 0 || (ci.blockers & bb(from) != 0 && line(ci.ksq, from) & bb(to) == 0)
    }

    /// Whether `us` has anything but pawns and the king (null-move safety).
    pub fn has_non_pawn_material(&self, us: usize) -> bool {
        (self.colors[us] & !(self.pieces[PAWN] | self.pieces[KING])) != 0
    }

    /// Dead draws by material: K v K, K+minor v K.
    pub fn insufficient_material(&self) -> bool {
        if self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] != 0 {
            return false;
        }
        (self.pieces[KNIGHT] | self.pieces[BISHOP]).count_ones() <= 1
    }

    /// Finds the legal move with this UCI spelling.
    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let mut list = crate::movegen::MoveList::new();
        crate::movegen::generate_all(self, &mut list);
        list.iter().find(|m| m.to_uci() == s)
    }
}

fn idx_to_piece(idx: usize) -> u8 {
    // PIECE_CHARS is "PpNnBbRrQqKk": index == piece code.
    idx as u8
}

pub fn piece_char(p: u8) -> char {
    PIECE_CHARS[p as usize] as char
}

impl std::fmt::Display for Position {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for r in (0..8).rev() {
            for file in 0..8 {
                let p = self.board[r * 8 + file];
                let c = if p == NO_PIECE { '.' } else { piece_char(p) };
                write!(f, " {c}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "fen: {}", self.to_fen())?;
        write!(f, "key: {:016x}", self.hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Positions no game can reach are refused, or read without the part
    /// that cannot be (each of these used to crash the engine).
    #[test]
    fn impossible_fens() {
        crate::attacks::init();
        for bad in [
            // 40 pieces; nine pawns; more queens than pawns could become; and
            // the one whose 300-odd moves overran the move list.
            "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w - - 0 1",
            "4k3/8/8/8/P7/8/PPPPPPPP/4K3 w - - 0 1",
            "4k3/8/8/8/8/QQQ5/PPPPPPP1/4K3 w - - 0 1",
            "knQQQQQQ/ppQ4Q/QQ5Q/Q6Q/Q6Q/Q6Q/Q6Q/QQQQQQQK w - - 0 1",
        ] {
            assert!(Position::from_fen(bad).is_err(), "{bad}");
        }
        for (fen, ep) in [
            ("4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1", false),       // no pawn to take
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", true),
            ("4k3/3n4/8/3pP3/8/8/8/4K3 w - d6 0 1", false),    // it cannot have come from d7
            ("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", true),
            ("4k3/8/4p3/3P4/8/8/8/4K3 b - e5 0 1", false),     // the wrong rank
            ("4k3/8/8/8/8/8/3pP3/4K3 w - d1 0 1", false),
        ] {
            let Ok(pos) = Position::from_fen(fen) else { continue };
            assert_eq!(pos.ep != NO_SQ, ep, "{fen}");
            let mut list = crate::movegen::MoveList::new();
            crate::movegen::generate_all(&pos, &mut list);
            for m in list.iter() {
                pos.clone().make(m);
            }
        }
        // A promoted queen, and all sixteen pieces with one pawn promoted.
        for good in ["4k3/8/8/8/8/QQ6/PPPPPPP1/4K3 w - - 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPN/RNBQKBNR w KQkq - 0 1"] {
            assert!(Position::from_fen(good).is_ok(), "{good}");
        }
    }
}
