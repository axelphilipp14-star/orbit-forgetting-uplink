# Projet 12 — Phase 3b — confirmer la piste « réservoir de 1 000 » (12/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 3b — plan v2 » (critiqué par GPT,
# feu vert d'Axel le 12/12/2026). Réplication de la recette choisie en phase 3 (100 plus sûres par classe, 2 tours,
# réparation E1 1 000 pas, taux 0,01), sur 10 graines NEUVES (5 à 14), tous réglages fixés d'avance (aucun choix
# sur la validation). Témoins : E1-200 et E1-1000 (banque seule).
#   T500 / T1000 / T2000 / T5000 : les plus sûres ; H1000 / H5000 : au hasard parmi les images rangées dans la classe.
# H4b : T1000 − E1-1000. H6 : H5000 − T5000. Utile si borne basse > +3 points ; réel si > 0 ; perdue si borne haute < 0.
# Même juge (b7a44157d180527d). Kaggle : GPU T4, Internet activé. Test local : python3 projet12_p3b.py --faux

import copy, hashlib, inspect, io, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FAUX = "--faux" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SORTIE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("p12_sortie")
os.makedirs(SORTIE, exist_ok=True)

GRAINE_PARTAGE = 0
LOT, TAUX, MOMENTUM, EPOQUES = 128, 0.01, 0.9, 5
GRAINES = list(range(5, 15))    # graines neuves, jamais utilisées
TIRAGES_EN_PLUS = [1, 2]        # robustesse exploratoire : autres tirages de classes, graine 0
EPOQUES_SONDE = 20
BANQUE = 5
TAILLES_R = [500, 1000, 2000, 5000]
CONDITIONS = [("T", 500), ("T", 1000), ("T", 2000), ("T", 5000), ("H", 1000), ("H", 5000)]
M, TOURS = 100, 2
E1_DEPART = (200, 0.01)         # tête de départ et tête du tour 1 (comme en phase 3)
E1_FINAL = (1000, 0.01)         # réparation finale, fixée d'avance (réglage choisi en phase 3)
E1_TEMOINS = {"E1_200": (200, 0.01), "E1_1000": (1000, 0.01)}
PAR_CLASSE_E1 = 12
SEUIL_UTILE = 0.03
D_REF, D_TOL = 0.870, 0.07
if FAUX:
    EPOQUES, EPOQUES_SONDE, GRAINES, TIRAGES_EN_PLUS = 1, 2, [5, 6, 7], [1]
    TAILLES_R, M = [50, 100, 150, 200], 20
    CONDITIONS = [("T", 50), ("T", 100), ("T", 150), ("T", 200), ("H", 100), ("H", 200)]
    E1_DEPART, E1_FINAL = (20, 0.01), (50, 0.01)
    E1_TEMOINS = {"E1_200": (20, 0.01), "E1_1000": (50, 0.01)}
N_REF, N_GRAND = CONDITIONS[1][1], CONDITIONS[3][1]   # 1 000 et 5 000 (100 et 200 en --faux)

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


# =========================== OUTILS DE LA PHASE 3b ===========================
def selectionner(tete, FR, t1, regle, M, gen):
    """Pour chaque ancienne classe c : candidates = images de R rangées dans c par la tête.
    « T » : les M plus sûres (départage : indice le plus petit). « H » : M au hasard parmi les mêmes candidates.
    Moins de M candidates : on prend celles qui existent."""
    with torch.no_grad():
        p = F.softmax(tete(FR), dim=1); conf, pred = p.max(1)
    idx, lab, cand_n = [], [], []
    for c in t1:
        cand = torch.nonzero(pred == c).flatten(); cand_n.append(int(len(cand)))
        if len(cand):
            if regle == "T":
                cand = cand[torch.sort(-conf[cand], stable=True).indices][:M]
            else:
                cand = cand[torch.randperm(len(cand), generator=gen).to(cand.device)][:M]
        idx.append(cand); lab.append(torch.full((len(cand),), c, device=FR.device, dtype=torch.long))
    return torch.cat(idx), torch.cat(lab), cand_n


def diag_pseudo(idx, lab, yR, t1, cand_n):
    """Diagnostic (vraies étiquettes cachées) : gardées, justes, erreurs vers une autre ANCIENNE classe."""
    vrai = yR[idx]
    t1t = torch.tensor(t1, device=vrai.device)
    faux_ = vrai != lab
    vers_anc = faux_ & torch.isin(vrai, t1t)
    return {"gardees": int(len(lab)), "justes": int((~faux_).sum()), "erreurs_vers_ancienne": int(vers_anc.sum()),
            "par_classe": {str(c): [int((lab == c).sum()), int(((lab == c) & ~faux_).sum()), cand_n[i]]
                           for i, c in enumerate(t1)}}


# =========================== UN PASSAGE ===========================
def un_run(X, Y, y_np, x_u8, ent, val, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yv, yt = y_np[val], y_np[test]
    Xv, Xt = X[torch.from_numpy(val).to(DEV)], X[torch.from_numpy(test).to(DEV)]
    rng = np.random.default_rng(10_000 + graine)
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    ordre = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banque = np.concatenate([ordre[c][:BANQUE] for c in t1])
    sb = set(banque.tolist())
    cand_R = np.array([i for i in ent if i not in sb])
    R_tout = np.random.default_rng(20_000 + graine).permutation(cand_R)[:max(TAILLES_R)]
    assert not (set(R_tout.tolist()) & sb)
    assert not ((set(R_tout.tolist()) | sb) & (set(val.tolist()) | set(test.tolist())))
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    t0 = time.time()
    r = {"graine": graine, "t1": t1, "t2": t2, "cond": {}, "pseudo": {}}

    m1 = nouveau_modele(graine); entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = {"val": mesure(predire(m1, Xv), yv, t1, t2), "test": mesure(predire(m1, Xt), yt, t1, t2)}
    m0 = copy.deepcopy(m1); entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)
    Fn, Fv, Ft = traits(m0, X[i2]), traits(m0, Xv), traits(m0, Xt)
    Yn = Y[i2]
    ev = lambda fn: evaluer(fn, Fv, yv, Ft, yt, t1, t2)
    e1 = lambda Fa, Ya, pas, lr: e1_equilibre(m0.fc, Fn, Yn, Fa, Ya, t1, t2, pas, lr, graine + 5)
    r["cond"]["C0"] = ev(m0.fc)
    ient = torch.from_numpy(ent).to(DEV)
    r["cond"]["D"] = ev(sonde(traits(m0, X[ient]), Y[ient], graine))
    ib = torch.from_numpy(banque).to(DEV); Fb, Yb = traits(m0, X[ib]), Y[ib]
    for nom, (pas, lr) in E1_TEMOINS.items():
        r["cond"][nom] = ev(e1(Fb, Yb, pas, lr))

    iR = torch.from_numpy(R_tout).to(DEV); FR_tout, yR_tout = traits(m0, X[iR]), Y[iR]
    tete0 = e1(Fb, Yb, *E1_DEPART)
    for regle, N in CONDITIONS:
        FR, yR = FR_tout[:N], yR_tout[:N]
        gen = torch.Generator(device="cpu").manual_seed(30_000 + graine + N)
        tete, diags = tete0, []
        for t in range(TOURS):
            idx, lab, cand_n = selectionner(tete, FR, t1, regle, M, gen)
            diags.append(diag_pseudo(idx, lab, yR, t1, cand_n))
            if t < TOURS - 1:
                tete = e1(torch.cat([Fb, FR[idx]]), torch.cat([Yb, lab]), *E1_DEPART)
        nom = f"{regle}{N}"
        r["pseudo"][nom] = diags
        r["cond"][nom] = ev(e1(torch.cat([Fb, FR[idx]]), torch.cat([Yb, lab]), *E1_FINAL))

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


def verdict(nom, d):
    if d["moy"] is None: return f"{nom} NON CALCULABLE"
    lo, hi = d["ic95"]
    if lo > SEUIL_UTILE: return f"{nom} : GAIN UTILE (borne basse > +3 points)"
    if lo > 0: return f"{nom} : GAIN RÉEL MAIS PETIT (borne basse entre 0 et +3 points)"
    if hi < 0: return f"{nom} : PERDUE (borne haute < 0)"
    return f"{nom} : INDÉTERMINÉE"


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
              f"durée={r['duree_min']:.1f} min", flush=True)

    # ======================= SYNTHÈSE (tirage 0, graines 5 à 14) =======================
    alertes = []
    exclus = [r["graine"] for r in res["runs"] if r["tirage"] == 0 and r["baisse_test"] < 15]
    if exclus: alertes.append(f"Passages exclus (baisse < 15 points) : graines {exclus}")
    princ = [r for r in res["runs"] if r["tirage"] == 0 and r["graine"] not in exclus]
    autres = [r for r in res["runs"] if r["tirage"] != 0]
    mD = float(np.mean([r["cond"]["D"]["test"]["recuperation"] for r in princ]))
    if abs(mD - D_REF) > D_TOL: alertes.append(f"D = {100 * mD:.1f} %, à plus de 7 points de 87 % : ne pas conclure")
    def parts(k, runs=princ): return [r["cond"][k]["test"]["part_plafond"] for r in runs]
    def ligne(k):
        ps = parts(k)
        if any(p is None for p in ps): return {"part": None, "ic95": [None, None], "par_graine": ps}
        m_, lo, hi = intervalle(ps); return {"part": m_, "ic95": [lo, hi], "par_graine": ps}
    def diff(a, b, runs=princ):
        pa, pb = parts(a, runs), parts(b, runs)
        if any(p is None for p in pa + pb): return {"moy": None, "ic95": [None, None], "par_graine": None}
        d = [u - v for u, v in zip(pa, pb)]; m_, lo, hi = intervalle(d)
        return {"moy": m_, "ic95": [lo, hi], "par_graine": d}
    noms_c = list(E1_TEMOINS) + [f"{rg}{N}" for rg, N in CONDITIONS]
    table = {k: ligne(k) for k in noms_c}
    for k in noms_c:
        if k not in E1_TEMOINS:
            table[k]["diff_E1_1000"] = diff(k, "E1_1000"); table[k]["diff_E1_200"] = diff(k, "E1_200")
            dl = [r["pseudo"][k][-1] for r in princ]
            table[k]["gardees_moy"] = float(np.mean([d_["gardees"] for d_ in dl]))
            table[k]["justesse_moy"] = float(np.mean([d_["justes"] / d_["gardees"] for d_ in dl if d_["gardees"]]))
            table[k]["part_erreurs_vers_ancienne"] = float(np.mean(
                [d_["erreurs_vers_ancienne"] / max(1, d_["gardees"] - d_["justes"]) for d_ in dl]))
    d4 = diff(f"T{N_REF}", "E1_1000"); d6 = diff(f"H{N_GRAND}", f"T{N_GRAND}")
    h4b, h6 = verdict("H4b", d4), verdict("H6", d6)
    robust = {f"tirage{r['tirage']}": {
        "T1000_moins_E1_1000": None if r["cond"][f"T{N_REF}"]["test"]["part_plafond"] is None else
            r["cond"][f"T{N_REF}"]["test"]["part_plafond"] - r["cond"]["E1_1000"]["test"]["part_plafond"],
        "H5000_moins_T5000": None if r["cond"][f"H{N_GRAND}"]["test"]["part_plafond"] is None else
            r["cond"][f"H{N_GRAND}"]["test"]["part_plafond"] - r["cond"][f"T{N_GRAND}"]["test"]["part_plafond"]}
        for r in autres}
    res.update({"table": table, "H4b": h4b, "H4b_diff": d4, "H6": h6, "H6_diff": d6, "alertes": alertes,
                "robustesse": robust})
    with open(os.path.join(SORTIE, "p12_phase3b.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False)

    pc = lambda v: "  —  " if v is None else f"{100 * v:5.1f}"
    iv = lambda e: f"[{pc(e['ic95'][0])};{pc(e['ic95'][1])}]"
    print(f"\n================ PHASE 3b — SYNTHÈSE (test, tirage 0, {len(princ)} graines neuves) ================")
    for k in noms_c:
        t_ = table[k]
        s = f"{k:8s} part={pc(t_['part'])} {iv(t_)}"
        if k not in E1_TEMOINS:
            s += (f"  −E1_1000={pc(t_['diff_E1_1000']['moy'])} {iv(t_['diff_E1_1000'])}"
                  f"  −E1_200={pc(t_['diff_E1_200']['moy'])}  gardées={t_['gardees_moy']:.0f}"
                  f"  justesse={t_['justesse_moy']:.3f}  erreurs→ancienne={t_['part_erreurs_vers_ancienne']:.2f}")
        print(s)
    print(f"H4b T{N_REF} − E1_1000 = {pc(d4['moy'])} {iv(d4)}  → {h4b}")
    print(f"H6  H{N_GRAND} − T{N_GRAND} = {pc(d6['moy'])} {iv(d6)}  → {h6}")
    print("ALERTES :", alertes or "aucune")
    print("Robustesse (exploratoire) :", json.dumps(robust, ensure_ascii=False))


if __name__ == "__main__":
    main()
