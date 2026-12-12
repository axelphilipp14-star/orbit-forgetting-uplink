# Projet 12 — Phase 0b-bis — corrections de la dernière couche à zéro octet (10/12/2026)
# Correctifs après la phase 0b : E5 avait une grille trop étroite (δ ≤ 20 alors que l'écart des sorties va
# de 14 à 62) ; E3 (variante BiC) était instable (descente de gradient sur des sorties d'échelle ~30).
# E5 : δ de 0 à 100 par pas de 1. E3 : (α, β) cherchés sur une grille, au minimum de l'entropie croisée
# sur le jeu de calibrage. Calcul GPU rendu déterministe. Même règle de décision qu'en phase 0b.
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 0b — plan ».
# Même montage, mêmes graines, même juge (b7a44157d180527d) que la phase 0.
# Conditions : C0, C1, D (rappels) ; E1 lots équilibrés ; E2 WA ; E3 variante BiC ; E4 plus proche moyenne ;
# E5 décalage constant. Choix de la méthode sur la VALIDATION, décision sur le TEST.
# Kaggle : GPU T4, Internet activé. Test local : python3 projet12_p0b.py --faux

import copy, hashlib, inspect, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FAUX = "--faux" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SORTIE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("p12_sortie")
os.makedirs(SORTIE, exist_ok=True)

GRAINE_PARTAGE = 0
LOT, TAUX, MOMENTUM, EPOQUES = 128, 0.01, 0.9, 5
PAS_TETE = 200                  # réglage de la dernière couche (C1, C1b)
LOT_NEUF, LOT_BANQUE = 112, 16  # composition d'un lot de replay
TAILLES_BANQUE = [2, 5, 10]     # images par ancienne classe
GRAINES = [0, 1, 2, 3, 4]
TIRAGES_EN_PLUS = [1, 2]        # robustesse : autres tirages de classes, graine 0
EPOQUES_SONDE = 20
if FAUX:
    EPOQUES, PAS_TETE, EPOQUES_SONDE, GRAINES, TIRAGES_EN_PLUS = 1, 20, 2, [0, 1], [1]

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
    """Entraînement complet (BatchNorm en mode entraînement). Avec banque : 112 neuves + 16 banque par lot,
    même nombre de pas que sans banque."""
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(m.parameters(), lr=TAUX, momentum=MOMENTUM)
    taille = LOT if banque is None else LOT_NEUF
    pas = 0
    for _ in range(epoques):
        m.train()
        ordre = torch.randperm(len(X), generator=g).to(DEV)
        for i in range(0, len(X), taille):
            j = ordre[i:i + taille]; xb, yb = X[j], Y[j]
            if banque is not None:
                k = torch.randint(0, len(banque[0]), (LOT_BANQUE,), generator=g).to(DEV)
                xb = torch.cat([xb, banque[0][k]]); yb = torch.cat([yb, banque[1][k]])
            perte = F.cross_entropy(m(xb), yb)
            opt.zero_grad(); perte.backward(); opt.step(); pas += 1
    return pas


def regler_tete(tete, F_neuf, Y_neuf, F_banque, Y_banque, pas, graine):
    """Règle la seule dernière couche sur des traits figés. Lots : 112 neuves + 16 banque,
    ou banque seule si F_neuf est None (C1b)."""
    tete = copy.deepcopy(tete); tete.train()
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(tete.parameters(), lr=TAUX, momentum=MOMENTUM)
    for _ in range(pas):
        k = torch.randint(0, len(F_banque), (LOT_BANQUE if F_neuf is not None else len(F_banque),),
                          generator=g).to(DEV)
        fb, yb = F_banque[k], Y_banque[k]
        if F_neuf is not None:
            j = torch.randint(0, len(F_neuf), (LOT_NEUF,), generator=g).to(DEV)
            fb = torch.cat([F_neuf[j], fb]); yb = torch.cat([Y_neuf[j], yb])
        perte = F.cross_entropy(tete(fb), yb)
        opt.zero_grad(); perte.backward(); opt.step()
    return tete


@torch.no_grad()
def predire_tete(tete, F_):
    return tete(F_).argmax(1).cpu().numpy()


def sonde(F_ent, Y_ent, graine):
    """D : nouvelle dernière couche, entraînée sur TOUT l'entraînement des 10 classes (diagnostic)."""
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


def mesure(pred, y, t1, t2):
    return {"anciennes": juge_precision(pred, y, t1), "nouvelles": juge_precision(pred, y, t2),
            "toutes": juge_precision(pred, y, range(10))}


def intervalle(valeurs, n=10_000):
    rng = np.random.default_rng(0); v = np.asarray(valeurs, float)
    moy = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


# ---------------------------------------------------------------------------
# PHASE 0b : corrections de la dernière couche à zéro octet (E1 à E5), corps de C0 figé.
# ---------------------------------------------------------------------------
GRILLE_E1 = [(p, lr) for p in ([200, 1000] if not FAUX else [20, 50]) for lr in (0.01, 0.1)]
GRILLE_E3 = ["grille"]                               # (α, β) par recherche sur grille
GRILLE_E5 = [float(k) for k in range(101)]            # 0 à 100 par pas de 1
ALPHAS_E3 = torch.linspace(0.0, 1.5, 31)
BETAS_E3 = torch.linspace(-100.0, 20.0, 241)
PAR_CLASSE_E1 = 12


def e1_equilibre(tete0, F_neuf, Y_neuf, F_banque, Y_banque, t1, t2, pas, lr, graine):
    """E1 : poids ET biais des 10 classes réglés sur des lots équilibrés (12 images par classe)."""
    tete = copy.deepcopy(tete0); tete.train()
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(tete.parameters(), lr=lr, momentum=MOMENTUM)
    idx_par_classe = {}
    for c in t1: idx_par_classe[c] = ("b", torch.nonzero(Y_banque == c).flatten())
    for c in t2: idx_par_classe[c] = ("n", torch.nonzero(Y_neuf == c).flatten())
    for _ in range(pas):
        fs, ys = [], []
        for c, (src, idx) in idx_par_classe.items():
            k = idx[torch.randint(0, len(idx), (PAR_CLASSE_E1,), generator=g).to(idx.device)]
            fs.append((F_banque if src == "b" else F_neuf)[k]); ys.append(torch.full((PAR_CLASSE_E1,), c, device=DEV))
        perte = F.cross_entropy(tete(torch.cat(fs)), torch.cat(ys))
        opt.zero_grad(); perte.backward(); opt.step()
    return tete


def e2_wa(tete0, t1, t2):
    """E2 : WA seule. Poids (et biais) des nouvelles classes × γ = norme moyenne anciennes / nouvelles."""
    tete = copy.deepcopy(tete0)
    with torch.no_grad():
        n = tete.weight.norm(dim=1)
        gamma = (n[t1].mean() / n[t2].mean()).item()
        tete.weight[t2] *= gamma; tete.bias[t2] *= gamma
    return tete, gamma


def e3_bic(tete0, F_cal, Y_cal, t2, pas, graine):
    """E3 : variante de BiC. Sorties des nouvelles classes → α·o + β. (α, β) = minimum de l'entropie croisée
    sur le jeu de calibrage équilibré, cherché sur une grille (stable, sans taux d'apprentissage)."""
    masque = torch.zeros(10, dtype=torch.bool, device=DEV); masque[t2] = True
    with torch.no_grad():
        o = tete0(F_cal); meilleur = (float("inf"), 1.0, 0.0)
        for a in ALPHAS_E3.tolist():
            for b in BETAS_E3.tolist():
                perte = F.cross_entropy(torch.where(masque, a * o + b, o), Y_cal).item()
                if perte < meilleur[0]: meilleur = (perte, a, b)
    a, b = torch.tensor(meilleur[1], device=DEV), torch.tensor(meilleur[2], device=DEV)
    return (lambda F_: torch.where(masque, a * tete0(F_) + b, tete0(F_))), (a.item(), b.item())


def e4_ncm(F_banque, Y_banque, F_neuf, Y_neuf, t1, t2):
    """E4 : plus proche moyenne. Traits normalisés avant la moyenne, moyennes renormalisées."""
    protos = torch.zeros(10, F_neuf.shape[1], device=DEV)
    for c in t1: protos[c] = F.normalize(F_banque[Y_banque == c], dim=1).mean(0)
    for c in t2: protos[c] = F.normalize(F_neuf[Y_neuf == c], dim=1).mean(0)
    protos = F.normalize(protos, dim=1)
    return lambda F_: F.normalize(F_, dim=1) @ protos.T


def e5_decalage(tete0, t1, delta):
    masque = torch.zeros(10, device=DEV); masque[t1] = 1.0
    return lambda F_: tete0(F_) + delta * masque


def evaluer(fn, Fv, yv, Ft, yt, t1, t2):
    with torch.no_grad():
        pv = fn(Fv).argmax(1).cpu().numpy(); pt = fn(Ft).argmax(1).cpu().numpy()
    return {"val": mesure(pv, yv, t1, t2), "test": mesure(pt, yt, t1, t2)}


def un_run_0b(X, Y, y_np, ent, val, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yv, yt = y_np[val], y_np[test]
    Xv, Xt = X[torch.from_numpy(val).to(DEV)], X[torch.from_numpy(test).to(DEV)]
    rng = np.random.default_rng(10_000 + graine)          # mêmes banques qu'en phase 0
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    ordre_par_classe = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banques = {b: np.concatenate([ordre_par_classe[c][:b] for c in t1]) for b in (5, 10)}
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    t0 = time.time()
    r = {"graine": graine, "t1": t1, "t2": t2, "cond": {}, "diag": {}}

    m1 = nouveau_modele(graine); entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = {"val": mesure(predire(m1, Xv), yv, t1, t2), "test": mesure(predire(m1, Xt), yt, t1, t2)}
    m0 = copy.deepcopy(m1); entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)

    Fn, Fv, Ft = traits(m0, X[i2]), traits(m0, Xv), traits(m0, Xt)
    Yn = Y[i2]
    ev = lambda fn: evaluer(fn, Fv, yv, Ft, yt, t1, t2)
    r["cond"]["C0"] = ev(m0.fc)
    ient = torch.from_numpy(ent).to(DEV)
    r["cond"]["D"] = ev(sonde(traits(m0, X[ient]), Y[ient], graine))

    for b, ib_np in banques.items():
        ib = torch.from_numpy(ib_np).to(DEV); Fb, Yb = traits(m0, X[ib]), Y[ib]
        r["cond"][f"C1_b{b}"] = ev(regler_tete(m0.fc, Fn, Yn, Fb, Yb, PAS_TETE, graine + 2))
        for pas, lr in GRILLE_E1:
            r["cond"][f"E1_b{b}_p{pas}_lr{lr}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fb, Yb, t1, t2, pas, lr, graine + 5))
        # E3 : jeu de calibrage = banque + autant d'images neuves par classe
        g = np.random.default_rng(20_000 + graine)
        neuves = np.concatenate([g.choice([i for i in ent2 if y_np[i] == c], b, replace=False) for c in t2])
        icn = torch.from_numpy(neuves).to(DEV)
        Fcal = torch.cat([Fb, traits(m0, X[icn])]); Ycal = torch.cat([Yb, Y[icn]])
        for pas in GRILLE_E3:
            fn, ab = e3_bic(m0.fc, Fcal, Ycal, t2, pas, graine + 6)
            r["cond"][f"E3_b{b}_p{pas}"] = {**ev(fn), "alpha_beta": ab}
        r["cond"][f"E4_b{b}"] = ev(e4_ncm(Fb, Yb, Fn, Yn, t1, t2))
    tWA, gamma = e2_wa(m0.fc, t1, t2)
    r["cond"]["E2"] = {**ev(tWA), "gamma": gamma}
    for d in GRILLE_E5:
        r["cond"][f"E5_d{d}"] = ev(e5_decalage(m0.fc, t1, d))

    # ---- Diagnostics : normes de la dernière couche, et anomalie C3 < C1 ----
    def normes(fc):
        n = fc.weight.detach().norm(dim=1); return {"anciennes": n[t1].mean().item(), "nouvelles": n[t2].mean().item()}
    r["diag"]["normes_C0"] = normes(m0.fc)
    ib5 = torch.from_numpy(banques[5]).to(DEV)
    m2 = copy.deepcopy(m1); entrainer(m2, X[i2], Y[i2], EPOQUES, graine + 1, banque=(X[ib5], Y[ib5]))
    r["diag"]["normes_C2"] = normes(m2.fc)
    anc_v = torch.from_numpy(np.isin(yv, t1)).to(DEV)
    def sorties(fn, Fv_):
        with torch.no_grad(): o = fn(Fv_[anc_v])
        return {"moy_anciennes": o[:, t1].mean().item(), "moy_nouvelles": o[:, t2].mean().item()}
    tC1 = regler_tete(m0.fc, Fn, Yn, traits(m0, X[ib5]), Y[ib5], PAS_TETE, graine + 2)
    Fv2 = traits(m2, Xv)
    tC3 = regler_tete(m2.fc, traits(m2, X[i2]), Y[i2], traits(m2, X[ib5]), Y[ib5], PAS_TETE, graine + 2)
    r["diag"]["sorties_sur_anciennes_val"] = {"C0": sorties(m0.fc, Fv), "C1": sorties(tC1, Fv),
                                             "C2": sorties(m2.fc, Fv2), "C3": sorties(tC3, Fv2)}
    r["diag"]["C2_test"] = mesure(predire(m2, Xt), yt, t1, t2)
    del m2

    for part in ("val", "test"):
        a1 = r["A1"][part]["anciennes"]; a0 = r["cond"]["C0"][part]["anciennes"]
        r[f"baisse_{part}"] = 100 * (a1 - a0)
        for v in r["cond"].values():
            v[part]["recuperation"] = juge_recuperation(v[part]["anciennes"], a0, a1 - a0) if a1 > a0 else None
    r["duree_min"] = (time.time() - t0) / 60
    return r


def main_0b():
    assert EMPREINTE_JUGE == EMPREINTE_ATTENDUE, f"juge modifié : {EMPREINTE_JUGE}"
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    x, y, noms, classes = charger_eurosat()
    ent, val, test = partager(y)
    # test du juge et des fuites (repris de la phase 0)
    hasard = np.random.default_rng(1).integers(0, 10, len(test))
    assert FAUX or 0.07 < juge_precision(hasard, y[test], range(10)) < 0.13
    assert juge_precision(y[test], y[test], range(10)) == 1.0
    h = lambda i: hashlib.md5(x[i].tobytes()).hexdigest()
    ht = {h(i) for i in test}
    assert not ({noms[i] for i in test} & {noms[i] for i in ent}) and not any(h(i) in ht for i in ent)
    X = ((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MOY) / ECART).to(DEV)
    Y = torch.from_numpy(y).long().to(DEV)
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
           "faux": FAUX, "empreinte_juge": EMPREINTE_JUGE, "runs": []}
    plan = [(0, g) for g in GRAINES] + [(t, 0) for t in TIRAGES_EN_PLUS]
    for n, (tirage, graine) in enumerate(plan, 1):
        t1 = tirage_classes(tirage)
        print(f"=== Run {n}/{len(plan)} : tirage {tirage}, graine {graine}", flush=True)
        r = un_run_0b(X, Y, y, ent, val, test, t1, graine); r["tirage"] = tirage
        res["runs"].append(r)
        print(f"  baisse test={r['baisse_test']:.1f} pts  durée={r['duree_min']:.1f} min", flush=True)

    # ---------- Choix sur la VALIDATION (tirage 0, banque de 5), puis décision sur le TEST ----------
    princ = [r for r in res["runs"] if r["tirage"] == 0]
    def moy(k, part): return float(np.mean([r["cond"][k][part]["recuperation"] for r in princ]))
    familles = {"E1": [k for k in princ[0]["cond"] if k.startswith("E1_b5_")],
                "E2": ["E2"],
                "E3": [k for k in princ[0]["cond"] if k.startswith("E3_b5_")],
                "E4": ["E4_b5"],
                "E5": [k for k in princ[0]["cond"] if k.startswith("E5_")]}
    meilleurs = {f: max(ks, key=lambda k: moy(k, "val")) for f, ks in familles.items()}
    choix = max(meilleurs.values(), key=lambda k: moy(k, "val"))
    synth = {}
    for k in ["C0", "C1_b5", "D"] + list(meilleurs.values()) + ["C1_b10", "E4_b10"]:
        vals = [r["cond"][k]["test"]["recuperation"] for r in princ]
        m_, lo, hi = intervalle(vals)
        synth[k] = {"val_recup": moy(k, "val"), "test_recup": m_, "test_ic95": [lo, hi],
                    "test_anciennes": float(np.mean([r["cond"][k]["test"]["anciennes"] for r in princ])),
                    "test_nouvelles": float(np.mean([r["cond"][k]["test"]["nouvelles"] for r in princ]))}
    m_, lo, hi = synth[choix]["test_recup"], *synth[choix]["test_ic95"]
    if min(r["baisse_test"] for r in res["runs"]) < 15: verdict = "INVALIDE (baisse < 15 points)"
    elif lo >= 0.80: verdict = "TROU FERMÉ À ZÉRO OCTET (borne basse ≥ 80 %)"
    elif hi < 0.60: verdict = "TROU OUVERT (borne haute < 60 %)"
    else: verdict = "AMBIGU (entre 60 et 80 %)"
    ratios = [r["cond"][choix]["test"]["recuperation"] / r["cond"]["D"]["test"]["recuperation"] for r in princ
              if r["cond"]["D"]["test"]["recuperation"] > 0.05]
    if len(ratios) < len(princ):
        rm = rlo = rhi = float("nan"); secondaire = "NON CALCULABLE (la sonde D ne récupère presque rien)"
    else:
        rm, rlo, rhi = intervalle(ratios)
        secondaire = ("PART RÉPARABLE PAR LA DERNIÈRE COUCHE RÉPARÉE (borne basse ≥ 90 % de D)" if rlo >= 0.90
                      else "LA DERNIÈRE COUCHE RESTE LE MAILLON FAIBLE (borne basse < 90 % de D)")
    robust = {r["tirage"]: r["cond"][choix]["test"]["recuperation"] for r in res["runs"] if r["tirage"] != 0}
    zone = lambda v: "fermé" if v >= 0.80 else ("ouvert" if v < 0.60 else "ambigu")
    res.update({"meilleurs_par_famille": meilleurs, "choix": choix, "synthese": synth, "verdict": verdict,
                "part_du_plafond": {"moy": rm, "ic95": [rlo, rhi]}, "verdict_secondaire": secondaire,
                "robustesse": {str(k): v for k, v in robust.items()},
                "robustesse_meme_conclusion": all(zone(v) == zone(m_) for v in robust.values())})
    with open(os.path.join(SORTIE, "p12_phase0b_bis.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False)

    print("\n================ PHASE 0b-bis — SYNTHÈSE (test, tirage 0, 5 graines) ================")
    print("Meilleur réglage par famille (choisi sur la validation) :", meilleurs)
    for k, s in synth.items():
        print(f"{k:22s} val={100 * s['val_recup']:6.1f} %  test={100 * s['test_recup']:6.1f} %  "
              f"IC95=[{100 * s['test_ic95'][0]:6.1f} ; {100 * s['test_ic95'][1]:6.1f}]  "
              f"anc={s['test_anciennes']:.3f} nouv={s['test_nouvelles']:.3f}")
    print("Méthode choisie sur la validation :", choix)
    print("VERDICT :", verdict)
    print(f"Part du plafond D : {100 * rm:.1f} % IC95=[{100 * rlo:.1f} ; {100 * rhi:.1f}] → {secondaire}")
    print("Robustesse (autres tirages) :", {k: round(100 * v, 1) for k, v in robust.items()},
          "| même conclusion :", res["robustesse_meme_conclusion"])
    print("\nDiagnostics par passage (tirage, graine) :")
    for r in res["runs"]:
        d = r["diag"]
        print(f" t{r['tirage']} g{r['graine']} normes C0 {d['normes_C0']['anciennes']:.2f}/{d['normes_C0']['nouvelles']:.2f}"
              f" C2 {d['normes_C2']['anciennes']:.2f}/{d['normes_C2']['nouvelles']:.2f} | sorties anc/nouv sur anciennes : " +
              " ".join(f"{k} {v['moy_anciennes']:.2f}/{v['moy_nouvelles']:.2f}" for k, v in d["sorties_sur_anciennes_val"].items()) +
              f" | gamma WA {r['cond']['E2']['gamma']:.2f}")
    print("\nJSON compact (archivage) :")
    compact = {"choix": choix, "verdict": verdict, "secondaire": secondaire, "synthese": synth,
               "runs": [{"tirage": r["tirage"], "graine": r["graine"], "baisse_test": round(r["baisse_test"], 2),
                         "test_anc_nouv": {k: [round(r["cond"][k]["test"]["anciennes"], 3), round(r["cond"][k]["test"]["nouvelles"], 3)]
                                           for k in ["C0", "C1_b5", "D", "E2", "E4_b5", "E4_b10"] + list(meilleurs.values())},
                         "diag": r["diag"]} for r in res["runs"]]}
    print(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main_0b()
