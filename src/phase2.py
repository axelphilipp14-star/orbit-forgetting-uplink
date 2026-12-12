# Projet 12 — Phase 2 — le satellite choisit quoi demander (11/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 2 — plan v2 » (critiqué par GPT,
# feu vert d'Axel le 11/12/2026).
# Même montage, mêmes graines, mêmes banques, même juge (b7a44157d180527d) que les phases 0b-bis et 1.
# Scénario A : le sol ne voit pas le corps actuel ; il a les images étiquetées et le modèle d'avant le lancement.
# Toutes les stratégies envoient exactement 5 × k images. Réparation à bord : E1 (réglages choisis sur la validation).
#   S0 hasard ; S1 le satellite répartit le budget entre classes selon l'oubli estimé sur sa banque
#   (laisser-un-de-côté) ; S2 herding (iCaRL) ; S3 couverture k-center (Sener et Savarese 2018) ;
#   S5 BADGE adapté (Ash et al. 2020) ; S4 = répartition S1 + couverture S3 ;
#   SO-classes = répartition selon l'oubli RÉEL, mesuré sur un jeu de sélection à part (borne, non réalisable).
# Comparaison principale écrite avant : S4 contre S0, à k = 15 et 45.
# Kaggle : GPU T4, Internet activé. Test local : python3 projet12_p2.py --faux

import copy, hashlib, inspect, io, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FAUX = "--faux" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SORTIE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("p12_sortie")
os.makedirs(SORTIE, exist_ok=True)

GRAINE_PARTAGE = 0
LOT, TAUX, MOMENTUM, EPOQUES = 128, 0.01, 0.9, 5
GRAINES = [0, 1, 2, 3, 4]
TIRAGES_EN_PLUS = [1, 2]        # robustesse exploratoire : autres tirages de classes, graine 0
EPOQUES_SONDE = 20
BANQUE = 5                      # images par ancienne classe, déjà à bord
PART_SELECTION = 0.10           # jeu de sélection (SO-classes seulement), pris sur l'entraînement de la tâche 1
GRILLE_K = [5, 15, 45, 135]     # images par ancienne classe EN MOYENNE (total = 5 × k)
GRILLE_E1 = [(p, lr) for p in (200, 1000) for lr in (0.01, 0.1)]
E1_FIXE = (200, 0.01)           # réglage de E1 pour le laisser-un-de-côté et l'oubli réel (choisi en phase 0b et 1)
BONUS_REPARTITION = 0.1
PAR_CLASSE_E1 = 12
OCTETS_IMAGE = 64 * 64 * 3 + 1
OCTETS_MESSAGE = 5 * 2          # S1, S4 : 5 nombres sur 2 octets
SEUIL_H3 = 0.03
D_REF, D_TOL = 0.870, 0.07
STRATEGIES = ["S0", "S1", "S2", "S3", "S5", "S4", "SO"]
if FAUX:
    EPOQUES, EPOQUES_SONDE, GRAINES, TIRAGES_EN_PLUS = 1, 2, [0, 1], [1]
    GRILLE_K = [2, 5, 10]
    GRILLE_E1 = [(p, lr) for p in (20, 50) for lr in (0.01, 0.1)]
    E1_FIXE = (20, 0.01)

# ============================== JUGE (figé) ==============================
# Ne pas modifier après l'essai court. Son empreinte est notée dans le résultat.
def juge_precision(predictions, etiquettes, classes_mesurees):
    """Précision sur les images dont l'étiquette est dans classes_mesurees.
    Sans masque : la prédiction est choisie parmi les 10 classes."""
    predictions = np.asarray(predictions); etiquettes = np.asarray(etiquettes)
    garde = np.isin(etiquettes, list(classes_mesurees))
    if garde.sum() == 0:
        raise ValueError("aucune image des classes mesurées")
    return float((predictions[garde] == etiquettes[garde]).mean())

def juge_recuperation(a2_cx, a2_c0, baisse):
    return (a2_cx - a2_c0) / baisse
# ========================================================================
EMPREINTE_JUGE = hashlib.sha256(
    (inspect.getsource(juge_precision) + inspect.getsource(juge_recuperation)).encode()).hexdigest()[:16]
EMPREINTE_ATTENDUE = "b7a44157d180527d"


def charger_eurosat():
    if FAUX:
        rng = np.random.default_rng(0)
        n = 1000
        y = np.repeat(np.arange(10), n // 10)
        x = rng.integers(0, 200, (n, 64, 64, 3), dtype=np.uint8)
        x[..., 0] = np.clip(x[..., 0].astype(int) // 4 + y[:, None, None] * 20, 0, 255)
        return x, y, [f"faux_{i}.jpg" for i in range(n)], [f"classe{i}" for i in range(10)]
    from PIL import Image
    racine = None
    try:
        from torchvision.datasets import EuroSAT
        racine = EuroSAT(root=os.path.join(SORTIE, "donnees"), download=True).root
    except Exception as e:
        print("Téléchargement torchvision impossible :", repr(e)[:200])
    if racine is None or not os.path.isdir(racine):
        for base, dossiers, _ in os.walk("/kaggle/input"):
            if "AnnualCrop" in dossiers and "Forest" in dossiers:
                racine = base; break
    if racine is None:
        raise SystemExit("EuroSAT introuvable : activer Internet ou ajouter le jeu de données en entrée.")
    for base, dossiers, _ in os.walk(racine):
        if "AnnualCrop" in dossiers:
            racine = base; break
    classes = sorted(d for d in os.listdir(racine) if os.path.isdir(os.path.join(racine, d)))
    assert len(classes) == 10, classes
    X, Y, noms = [], [], []
    for c, nom_c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(racine, nom_c))):
            X.append(np.asarray(Image.open(os.path.join(racine, nom_c, f)).convert("RGB")))
            Y.append(c); noms.append(f"{nom_c}/{f}")
    return np.stack(X), np.array(Y), noms, classes


def partager(y):
    """70 / 10 / 20 par classe, graine fixe (identique à l'essai court)."""
    rng = np.random.default_rng(GRAINE_PARTAGE)
    ent, val, test = [], [], []
    for c in range(10):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx); a, b = int(0.7 * n), int(0.8 * n)
        ent += idx[:a].tolist(); val += idx[a:b].tolist(); test += idx[b:].tolist()
    return np.array(ent), np.array(val), np.array(test)


def tirage_classes(numero):
    """Tirage 0 = celui de l'essai court. Tirages 1, 2 : autres graines, forcément différents."""
    if numero == 0:
        rng = np.random.default_rng(GRAINE_PARTAGE)
        return sorted(rng.choice(10, 5, replace=False).tolist())
    t0 = tirage_classes(0)
    rng = np.random.default_rng(1000 + numero)
    while True:
        t = sorted(rng.choice(10, 5, replace=False).tolist())
        if t != t0 and t != sorted(set(range(10)) - set(t0)):
            return t


MOY = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ECART = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def nouveau_modele(graine):
    from torchvision.models import resnet18, ResNet18_Weights
    torch.manual_seed(graine)
    m = resnet18(weights=None if FAUX else ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m.to(DEV)


@torch.no_grad()
def predire(m, X):
    m.eval()
    return torch.cat([m(X[i:i + 512]).argmax(1) for i in range(0, len(X), 512)]).cpu().numpy()


@torch.no_grad()
def traits(m, X):
    """Sortie du corps (avant la dernière couche), BatchNorm figé."""
    m.eval(); corps = nn.Sequential(*list(m.children())[:-1])
    return torch.cat([corps(X[i:i + 512]).flatten(1) for i in range(0, len(X), 512)])


def entrainer(m, X, Y, epoques, graine, banque=None):
    """Entraînement complet (repris de la phase 0b-bis, sans changement)."""
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(m.parameters(), lr=TAUX, momentum=MOMENTUM)
    taille = LOT if banque is None else 112
    for _ in range(epoques):
        m.train()
        ordre = torch.randperm(len(X), generator=g).to(DEV)
        for i in range(0, len(X), taille):
            j = ordre[i:i + taille]; xb, yb = X[j], Y[j]
            if banque is not None:
                k = torch.randint(0, len(banque[0]), (16,), generator=g).to(DEV)
                xb = torch.cat([xb, banque[0][k]]); yb = torch.cat([yb, banque[1][k]])
            perte = F.cross_entropy(m(xb), yb)
            opt.zero_grad(); perte.backward(); opt.step()


def sonde(F_ent, Y_ent, graine):
    """D : nouvelle dernière couche, entraînée sur l'ENTRAÎNEMENT seul des 10 classes (jamais val ni test)."""
    torch.manual_seed(graine)
    tete = nn.Linear(F_ent.shape[1], 10).to(DEV)
    opt = torch.optim.SGD(tete.parameters(), lr=TAUX, momentum=MOMENTUM)
    g = torch.Generator(device="cpu").manual_seed(graine)
    for _ in range(EPOQUES_SONDE):
        ordre = torch.randperm(len(F_ent), generator=g).to(DEV)
        for i in range(0, len(F_ent), LOT):
            j = ordre[i:i + LOT]
            perte = F.cross_entropy(tete(F_ent[j]), Y_ent[j])
            opt.zero_grad(); perte.backward(); opt.step()
    return tete


def e1_equilibre(tete0, F_neuf, Y_neuf, F_anc, Y_anc, t1, t2, pas, lr, graine):
    """E1 (phase 0b) : poids ET biais des 10 classes réglés sur des lots équilibrés (12 images par classe).
    F_anc = traits des anciennes classes disponibles à bord (banque, + images reçues, ou traits synthétiques)."""
    tete = copy.deepcopy(tete0); tete.train()
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(tete.parameters(), lr=lr, momentum=MOMENTUM)
    idx_par_classe = {}
    for c in t1: idx_par_classe[c] = ("a", torch.nonzero(Y_anc == c).flatten())
    for c in t2: idx_par_classe[c] = ("n", torch.nonzero(Y_neuf == c).flatten())
    for _ in range(pas):
        fs, ys = [], []
        for c, (src, idx) in idx_par_classe.items():
            k = idx[torch.randint(0, len(idx), (PAR_CLASSE_E1,), generator=g).to(idx.device)]
            fs.append((F_anc if src == "a" else F_neuf)[k]); ys.append(torch.full((PAR_CLASSE_E1,), c, device=DEV))
        perte = F.cross_entropy(tete(torch.cat(fs)), torch.cat(ys))
        opt.zero_grad(); perte.backward(); opt.step()
    return tete


def moyenne_normalisee(F_):
    """Traits normalisés (longueur 1) AVANT la moyenne (comme E4 / iCaRL)."""
    return F.normalize(F_, dim=1).mean(0)


def f16(t):
    """Aller-retour en float16 : ce qui passe réellement par la liaison."""
    return t.half().float()


def ncm(protos):
    protos = F.normalize(protos, dim=1)
    return lambda F_: F.normalize(F_, dim=1) @ protos.T


def protos_nouvelles(F_neuf, Y_neuf, t2, dim):
    p = torch.zeros(10, dim, device=DEV)
    for c in t2: p[c] = moyenne_normalisee(F_neuf[Y_neuf == c])
    return p


def octets_jpeg(x_u8, indices):
    from PIL import Image
    total = 0
    for i in indices:
        buf = io.BytesIO(); Image.fromarray(x_u8[i]).save(buf, format="JPEG", quality=90)
        total += len(buf.getvalue()) + 1
    return total


def mesure(pred, y, t1, t2):
    return {"anciennes": juge_precision(pred, y, t1), "nouvelles": juge_precision(pred, y, t2),
            "toutes": juge_precision(pred, y, range(10))}


def evaluer(fn, Fv, yv, Ft, yt, t1, t2):
    with torch.no_grad():
        pv = fn(Fv).argmax(1).cpu().numpy(); pt = fn(Ft).argmax(1).cpu().numpy()
    return {"val": mesure(pv, yv, t1, t2), "test": mesure(pt, yt, t1, t2)}


def intervalle(valeurs, n=10_000):
    """Intervalle à 95 % par rééchantillonnage (bootstrap), comme en phase 0."""
    rng = np.random.default_rng(0); v = np.asarray(valeurs, float)
    moy = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


K_H3 = (15, 45) if not FAUX else (5, 10)


# =========================== SÉLECTION ===========================
def repartir(poids, total, dispo):
    """Répartit `total` images entre classes au prorata de `poids` (plus forts restes), plancher 1,
    plafond = images disponibles. Ordre de départage : indice de classe le plus petit."""
    poids = np.asarray(poids, float); n = len(poids)
    alloc = np.ones(n, int); reste = total - n
    while reste > 0:
        libre = alloc < dispo
        if not libre.any(): break
        w = np.where(libre, poids, 0.0)
        if w.sum() == 0: w = libre.astype(float)
        cible = w / w.sum() * reste
        ajout = np.minimum(np.floor(cible).astype(int), dispo - alloc)
        if ajout.sum() == 0:
            restes = np.where(libre, cible - np.floor(cible), -1.0)
            ajout = np.zeros(n, int); ajout[int(np.argmax(restes))] = 1
        alloc += ajout; reste = total - alloc.sum()
    return alloc


def choisir_hasard(idx_pool, n):
    return idx_pool[:n]                         # l'ordre du réservoir est déjà aléatoire (graine fixe)


def choisir_herding(Fpool, n):
    """Herding inspiré d'iCaRL : ajout glouton de l'image qui rapproche le plus la moyenne choisie
    de la moyenne de la classe. Traits normalisés (corps d'avant le lancement)."""
    Fn_ = F.normalize(Fpool, dim=1); mu = Fn_.mean(0)
    pris, somme = [], torch.zeros_like(mu)
    dispo = torch.ones(len(Fn_), dtype=torch.bool, device=Fn_.device)
    for t in range(1, n + 1):
        d = ((mu[None] - (somme[None] + Fn_) / t) ** 2).sum(1)
        d[~dispo] = float("inf")
        j = int(torch.argmin(d)); pris.append(j); dispo[j] = False; somme += Fn_[j]
    return pris


def choisir_couverture(Fpool, n):
    """k-center glouton (Sener et Savarese 2018) : départ à l'image la plus proche de la moyenne,
    puis l'image la plus loin de toutes celles déjà prises."""
    Fn_ = F.normalize(Fpool, dim=1); mu = Fn_.mean(0)
    j = int(torch.argmin(((Fn_ - mu) ** 2).sum(1))); pris = [j]
    dmin = ((Fn_ - Fn_[j]) ** 2).sum(1)
    for _ in range(n - 1):
        j = int(torch.argmax(dmin)); pris.append(j)
        dmin = torch.minimum(dmin, ((Fn_ - Fn_[j]) ** 2).sum(1))
    return pris


def choisir_badge(Fpool, logits_anc, n, graine):
    """BADGE adapté (Ash et al. 2020) : vecteur « gradient » de la tête d'avant le lancement
    (p − onehot(prédiction)) ⊗ trait, restreint aux anciennes classes ; puis tirage k-means++."""
    p = F.softmax(logits_anc, dim=1)
    oh = F.one_hot(p.argmax(1), p.shape[1]).float()
    G = ((p - oh)[:, :, None] * Fpool[:, None, :]).flatten(1)
    g = torch.Generator(device="cpu").manual_seed(50_000 + graine)
    j = int(torch.argmax(G.norm(dim=1))); pris = [j]
    dmin = ((G - G[j]) ** 2).sum(1)
    for _ in range(n - 1):
        w = dmin.clamp_min(0).cpu().double()
        if w.sum() <= 0: w = torch.ones_like(w)
        w[pris] = 0
        if w.sum() <= 0: break
        j = int(torch.multinomial(w / w.sum(), 1, generator=g)); pris.append(j)
        dmin = torch.minimum(dmin, ((G - G[j]) ** 2).sum(1))
    return pris


def rangs(v):
    v = np.asarray(v, float); o = np.argsort(v, kind="stable"); r = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        r[o[i:j + 1]] = (i + j) / 2.0; i = j + 1
    return r


def spearman(a, b):
    ra, rb = rangs(a), rangs(b)
    if ra.std() == 0 or rb.std() == 0: return None
    return float(np.corrcoef(ra, rb)[0, 1])


# =========================== UN PASSAGE ===========================
def un_run(X, Y, y_np, x_u8, ent, val, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yv, yt = y_np[val], y_np[test]
    Xv, Xt = X[torch.from_numpy(val).to(DEV)], X[torch.from_numpy(test).to(DEV)]
    rng = np.random.default_rng(10_000 + graine)          # mêmes banques qu'en phases 0, 0b et 1
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    ordre = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banque = np.concatenate([ordre[c][:BANQUE] for c in t1])
    n_sel = {c: int(PART_SELECTION * len(ordre[c])) for c in t1}
    selection = {c: ordre[c][BANQUE:BANQUE + n_sel[c]] for c in t1}
    reservoir = {c: ordre[c][BANQUE + n_sel[c]:] for c in t1}
    interdits = set(banque.tolist()) | set(np.concatenate(list(selection.values())).tolist())
    for c in t1: assert not (set(reservoir[c].tolist()) & interdits)
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    t0 = time.time()
    r = {"graine": graine, "t1": t1, "t2": t2, "cond": {}, "octets": {}, "choix": {}, "detection": {}}

    m1 = nouveau_modele(graine); entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = {"val": mesure(predire(m1, Xv), yv, t1, t2), "test": mesure(predire(m1, Xt), yt, t1, t2)}
    m0 = copy.deepcopy(m1); entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)

    Fn, Fv, Ft = traits(m0, X[i2]), traits(m0, Xv), traits(m0, Xt)
    Yn = Y[i2]
    ev = lambda fn: evaluer(fn, Fv, yv, Ft, yt, t1, t2)
    r["cond"]["C0"] = ev(m0.fc)
    ient = torch.from_numpy(ent).to(DEV)
    r["cond"]["D"] = ev(sonde(traits(m0, X[ient]), Y[ient], graine))
    ib = torch.from_numpy(banque).to(DEV); Fb, Yb = traits(m0, X[ib]), Y[ib]
    for pas, lr in GRILLE_E1:
        r["cond"][f"k0_E1_p{pas}_lr{lr}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fb, Yb, t1, t2, pas, lr, graine + 5))

    # ---- Détection à bord : laisser-un-de-côté sur la banque (E1, réglage fixe) ----
    pas_f, lr_f = E1_FIXE
    err_est = []
    for c in t1:
        rates = 0
        for j in torch.nonzero(Yb == c).flatten().tolist():
            garde = torch.ones(len(Yb), dtype=torch.bool, device=DEV); garde[j] = False
            tete = e1_equilibre(m0.fc, Fn, Yn, Fb[garde], Yb[garde], t1, t2, pas_f, lr_f, graine + 5)
            with torch.no_grad(): rates += int(tete(Fb[j:j + 1]).argmax(1).item() != c)
        err_est.append(rates / int((Yb == c).sum()))
    # ---- Oubli réel par classe (jeu de sélection, jamais envoyé) : pour SO-classes et la détection ----
    tete_b = e1_equilibre(m0.fc, Fn, Yn, Fb, Yb, t1, t2, pas_f, lr_f, graine + 5)
    err_reel = []
    for c in t1:
        isel = torch.from_numpy(selection[c]).to(DEV)
        with torch.no_grad(): err_reel.append(float((tete_b(traits(m0, X[isel])).argmax(1) != c).float().mean()))
    r["detection"] = {"err_estimee": err_est, "err_reelle": err_reel, "spearman": spearman(err_est, err_reel)}

    # ---- Traits pour choisir : corps et tête d'AVANT le lancement (m1), que le sol connaît ----
    Fres1, logit_res1, Fres0 = {}, {}, {}
    for c in t1:
        ir = torch.from_numpy(reservoir[c]).to(DEV)
        Fres1[c] = traits(m1, X[ir]); Fres0[c] = traits(m0, X[ir])
        with torch.no_grad(): logit_res1[c] = m1.fc(Fres1[c])[:, t1]
    dispo = np.array([len(reservoir[c]) for c in t1])

    for k in GRILLE_K:
        total = len(t1) * k
        uni = np.minimum(np.full(len(t1), k), dispo)
        rep_est = repartir(np.array(err_est) + BONUS_REPARTITION, total, dispo)
        rep_reel = repartir(np.array(err_reel) + BONUS_REPARTITION, total, dispo)
        plans = {"S0": (uni, "hasard"), "S1": (rep_est, "hasard"), "S2": (uni, "herding"),
                 "S3": (uni, "couverture"), "S5": (uni, "badge"), "S4": (rep_est, "couverture"),
                 "SO": (rep_reel, "hasard")}
        for s, (alloc, regle) in plans.items():
            pris_idx, Fs, Ys = [], [], []
            for ci, c in enumerate(t1):
                n = int(alloc[ci])
                if regle == "hasard": loc = list(range(n))
                elif regle == "herding": loc = choisir_herding(Fres1[c], n)
                elif regle == "couverture": loc = choisir_couverture(Fres1[c], n)
                else: loc = choisir_badge(Fres1[c], logit_res1[c], n, graine)
                loc_t = torch.tensor(loc, dtype=torch.long, device=DEV)
                pris_idx.append(reservoir[c][loc]); Fs.append(Fres0[c][loc_t]); Ys.append(torch.full((len(loc),), c, device=DEV))
            pris_idx = np.concatenate(pris_idx)
            assert len(set(pris_idx.tolist())) == len(pris_idx) and not (set(pris_idx.tolist()) & interdits)
            Fa, Ya = torch.cat([Fb] + Fs), torch.cat([Yb] + Ys)
            for pas, lr in GRILLE_E1:
                r["cond"][f"{s}_k{k}_E1_p{pas}_lr{lr}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fa, Ya, t1, t2, pas, lr, graine + 5))
            r["choix"][f"{s}_k{k}"] = {"repartition": [int(a) for a in alloc], "images": [int(i) for i in pris_idx]}
            r["octets"][f"{s}_k{k}"] = {"montants": len(pris_idx) * OCTETS_IMAGE,
                                        "jpeg": octets_jpeg(x_u8, pris_idx),
                                        "descendants": OCTETS_MESSAGE if s in ("S1", "S4") else 0}

    for part in ("val", "test"):
        a1 = r["A1"][part]["anciennes"]; a0 = r["cond"]["C0"][part]["anciennes"]
        r[f"baisse_{part}"] = 100 * (a1 - a0)
        for v in r["cond"].values():
            v[part]["recuperation"] = juge_recuperation(v[part]["anciennes"], a0, a1 - a0) if a1 > a0 else None
        rD = r["cond"]["D"][part]["recuperation"]
        for v in r["cond"].values():
            rc = v[part]["recuperation"]
            v[part]["part_plafond"] = rc / rD if (rc is not None and rD and rD > 0.05) else None
    r["duree_min"] = (time.time() - t0) / 60
    return r


def main():
    assert EMPREINTE_JUGE == EMPREINTE_ATTENDUE, f"juge modifié : {EMPREINTE_JUGE}"
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    x, y, noms, classes = charger_eurosat()
    ent, val, test = partager(y)
    hasard = np.random.default_rng(1).integers(0, 10, len(test))
    assert FAUX or 0.07 < juge_precision(hasard, y[test], range(10)) < 0.13
    assert juge_precision(y[test], y[test], range(10)) == 1.0
    h = lambda i: hashlib.md5(x[i].tobytes()).hexdigest()
    ht = {h(i) for i in test}
    assert not ({noms[i] for i in test} & {noms[i] for i in ent}) and not any(h(i) in ht for i in ent)
    X = ((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MOY) / ECART).to(DEV)
    Y = torch.from_numpy(y).long().to(DEV)
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
           "faux": FAUX, "empreinte_juge": EMPREINTE_JUGE, "classes": classes, "runs": []}
    plan = [(0, g) for g in GRAINES] + [(t, 0) for t in TIRAGES_EN_PLUS]
    for n, (tirage, graine) in enumerate(plan, 1):
        t1 = tirage_classes(tirage)
        print(f"=== Run {n}/{len(plan)} : tirage {tirage}, graine {graine}", flush=True)
        r = un_run(X, Y, y, x, ent, val, test, t1, graine); r["tirage"] = tirage
        res["runs"].append(r)
        print(f"  baisse test={r['baisse_test']:.1f} pts  D={100 * r['cond']['D']['test']['recuperation']:.1f} %  "
              f"détection spearman={r['detection']['spearman']}  durée={r['duree_min']:.1f} min", flush=True)

    # ======================= SYNTHÈSE (tirage 0, 5 graines) =======================
    princ = [r for r in res["runs"] if r["tirage"] == 0]
    autres = [r for r in res["runs"] if r["tirage"] != 0]
    cles = list(princ[0]["cond"])
    def moy_val(k): return float(np.mean([r["cond"][k]["val"]["recuperation"] for r in princ]))
    def parts(k, runs=princ): return [r["cond"][k]["test"]["part_plafond"] for r in runs]
    choix = {"k0": max([c for c in cles if c.startswith("k0_E1_")], key=moy_val)}
    for s in STRATEGIES:
        for k in GRILLE_K:
            choix[f"{s}_k{k}"] = max([c for c in cles if c.startswith(f"{s}_k{k}_E1_")], key=moy_val)

    def ligne(cle):
        ps = parts(cle)
        if any(p is None for p in ps): return {"part": None, "ic95": [None, None]}
        m_, lo, hi = intervalle(ps)
        return {"part": m_, "ic95": [lo, hi]}

    def diff(c_a, c_b, runs=princ):
        pa, pb = parts(c_a, runs), parts(c_b, runs)
        if any(p is None for p in pa + pb): return {"moy": None, "ic95": [None, None]}
        m_, lo, hi = intervalle([a - b for a, b in zip(pa, pb)])
        return {"moy": m_, "ic95": [lo, hi]}

    table = {"k0": ligne(choix["k0"])}
    for s in STRATEGIES:
        for k in GRILLE_K:
            c = choix[f"{s}_k{k}"]
            table[f"{s}_k{k}"] = {**ligne(c), "choix": c,
                                  "diff_S0": None if s == "S0" else diff(c, choix[f"S0_k{k}"]),
                                  "octets_bruts": princ[0]["octets"][f"{s}_k{k}"]["montants"],
                                  "octets_jpeg": float(np.mean([r["octets"][f"{s}_k{k}"]["jpeg"] for r in princ])),
                                  "descendants": princ[0]["octets"][f"{s}_k{k}"]["descendants"]}
    # Équivalent hasard : nombre d'images par classe au hasard donnant le même score (interpolation en log k)
    ks = np.array(GRILLE_K, float); s0 = np.array([table[f"S0_k{k}"]["part"] or 0 for k in GRILLE_K])
    def equiv(p):
        if p is None: return None
        if p <= s0[0]: return f"≤ {GRILLE_K[0]}"
        if p >= s0[-1]: return f"≥ {GRILLE_K[-1]}"
        i = int(np.searchsorted(s0, p)) if np.all(np.diff(s0) > 0) else None
        if i is None or i == 0: return None
        lk = np.log(ks[i - 1]) + (p - s0[i - 1]) / (s0[i] - s0[i - 1]) * (np.log(ks[i]) - np.log(ks[i - 1]))
        return round(float(np.exp(lk)), 1)
    for s in STRATEGIES:
        for k in GRILLE_K: table[f"{s}_k{k}"]["equivalent_hasard"] = equiv(table[f"{s}_k{k}"]["part"])
    b90 = {}
    for s in STRATEGIES:
        b90[s] = next((k for k in GRILLE_K if table[f"{s}_k{k}"]["ic95"][0] is not None
                       and table[f"{s}_k{k}"]["ic95"][0] >= 0.90), None)
    # ---- H3 : S4 contre S0 à k = 15 et 45 ----
    d = [table[f"S4_k{k}"]["diff_S0"] for k in K_H3]
    if any(x_["moy"] is None for x_ in d): h3 = "H3 NON CALCULABLE"
    elif all(x_["ic95"][0] > SEUIL_H3 for x_ in d): h3 = "H3 TIENT : choisir paie (S4 − S0 > +3 points aux deux budgets)"
    elif all(x_["ic95"][1] < SEUIL_H3 for x_ in d): h3 = "H3 PERDUE : choisir ne paie pas avec ces méthodes"
    else: h3 = "H3 INDÉTERMINÉE"
    # ---- Détection ----
    sp = [r["detection"]["spearman"] for r in princ if r["detection"]["spearman"] is not None]
    detection = {"spearman_par_graine": [r["detection"]["spearman"] for r in princ],
                 "spearman_moyen": float(np.mean(sp)) if sp else None,
                 "spearman_global": spearman(sum((r["detection"]["err_estimee"] for r in princ), []),
                                             sum((r["detection"]["err_reelle"] for r in princ), []))}
    # ---- Garde-fous ----
    alertes = []
    if min(r["baisse_test"] for r in res["runs"]) < 15: alertes.append("INVALIDE : baisse < 15 points")
    mD = float(np.mean([r["cond"]["D"]["test"]["recuperation"] for r in princ]))
    if abs(mD - D_REF) > D_TOL: alertes.append(f"D = {100 * mD:.1f} %, à plus de 7 points de 87 % : ne pas conclure")
    # ---- Robustesse (exploratoire) ----
    robust = {f"tirage{r['tirage']}": {f"k{k}": (lambda a, b: None if a is None or b is None else a - b)(
        r["cond"][choix[f"S4_k{k}"]]["test"]["part_plafond"], r["cond"][choix[f"S0_k{k}"]]["test"]["part_plafond"])
        for k in K_H3} for r in autres}
    res.update({"choix_reglages": choix, "table": table, "B90": b90, "H3": h3, "detection": detection,
                "alertes": alertes, "robustesse_S4_moins_S0": robust})
    with open(os.path.join(SORTIE, "p12_phase2.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False)

    pc = lambda v: "  —  " if v is None else f"{100 * v:5.1f}"
    print("\n================ PHASE 2 — SYNTHÈSE (test, tirage 0, 5 graines) ================")
    print("Part du plafond D, par graine. IC95 par rééchantillonnage. Différence appariée avec S0 (hasard).")
    print(f"k0 (banque seule) : {pc(table['k0']['part'])} [{pc(table['k0']['ic95'][0])};{pc(table['k0']['ic95'][1])}]")
    for k in GRILLE_K:
        print(f"--- k = {k} images par classe en moyenne ({len(princ[0]['t1']) * k} au total) ---")
        for s in STRATEGIES:
            t_ = table[f"{s}_k{k}"]; dd = t_["diff_S0"]
            print(f"  {s:3s} part={pc(t_['part'])} [{pc(t_['ic95'][0])};{pc(t_['ic95'][1])}]" +
                  ("" if dd is None else f"  S0 diff={pc(dd['moy'])} [{pc(dd['ic95'][0])};{pc(dd['ic95'][1])}]") +
                  f"  équiv. hasard={t_['equivalent_hasard']}  jpeg={t_['octets_jpeg']:.0f}  desc={t_['descendants']}")
    print("B90 (k par classe) :", b90)
    print("Détection :", json.dumps(detection, ensure_ascii=False))
    print(h3)
    print("ALERTES :", alertes or "aucune")
    print("Robustesse S4 − S0 (exploratoire) :", json.dumps(robust, ensure_ascii=False))
    print("\nJSON compact (archivage) :")
    compact = {k: res[k] for k in ("H3", "B90", "detection", "alertes", "robustesse_S4_moins_S0", "table")}
    compact["runs"] = [{"tirage": r["tirage"], "graine": r["graine"], "baisse_test": round(r["baisse_test"], 2),
                        "D_test": round(r["cond"]["D"]["test"]["recuperation"], 4), "detection": r["detection"],
                        "repartitions": {k_: v["repartition"] for k_, v in r["choix"].items() if k_.startswith(("S1", "S4", "SO"))}}
                       for r in res["runs"]]
    print(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
