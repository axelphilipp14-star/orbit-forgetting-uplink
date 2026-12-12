# Projet 12 — Phase 0 — RUN COMPLET (10/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 0 — plan complet v2 ».
# Essai court réussi le 10/12 (juge b7a44157d180527d, 5 s par époque sur T4).
#
# Question : l'oubli se répare-t-il presque entièrement À ZÉRO OCTET, avec la banque gardée à bord ?
# Conditions : C0, C1, C1b, C2, C3 (banques 2, 5 et 10 images par classe), D (sonde), R (référence).
# Décision (écrite avant) : Récupération(C3), banque 5/classe, 5 graines, intervalle à 95 %.
#   borne basse ≥ 80 % → trou fermé ; borne haute < 60 % → trou ouvert ; sinon ambigu.
#   Validité : baisse ≥ 15 points. Robustesse : 2 autres tirages de classes, 1 graine chacun.
#
# Kaggle : GPU T4, Internet activé. Durée estimée d'après l'essai court : ~25 à 35 min.
# Test local sans GPU ni téléchargement : python3 projet12_p0_complet.py --faux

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


def un_run(X, Y, y_np, ent, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yt = y_np[test]; Xt = X[test]
    rng = np.random.default_rng(10_000 + graine)
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    # banques emboîtées : celle de 2 est dans celle de 5, elle-même dans celle de 10
    ordre_par_classe = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banques = {b: np.concatenate([ordre_par_classe[c][:b] for c in t1]) for b in TAILLES_BANQUE}
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    r = {"graine": graine, "t1": t1, "t2": t2, "conditions": {}}
    t0 = time.time()

    m1 = nouveau_modele(graine)
    entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = mesure(predire(m1, Xt), yt, t1, t2)

    m0 = copy.deepcopy(m1)
    pas_c0 = entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)
    r["conditions"]["C0"] = {**mesure(predire(m0, Xt), yt, t1, t2), "pas_en_plus": 0}
    F_neuf = traits(m0, X[i2]); F_test0 = traits(m0, Xt)

    # D : sonde linéaire sur tout l'entraînement, après C0
    ient = torch.from_numpy(ent).to(DEV)
    tD = sonde(traits(m0, X[ient]), Y[ient], graine)
    r["conditions"]["D"] = {**mesure(predire_tete(tD, F_test0), yt, t1, t2), "pas_en_plus": None}

    for b in TAILLES_BANQUE:
        ib = torch.from_numpy(banques[b]).to(DEV)
        # C1 : dernière couche réglée sur banque + neuves, corps de C0 figé
        tC1 = regler_tete(m0.fc, F_neuf, Y[i2], traits(m0, X[ib]), Y[ib], PAS_TETE, graine + 2)
        r["conditions"][f"C1_b{b}"] = {**mesure(predire_tete(tC1, F_test0), yt, t1, t2), "pas_en_plus": PAS_TETE}
        # C1b : témoin, banque seule
        tC1b = regler_tete(m0.fc, None, None, traits(m0, X[ib]), Y[ib], PAS_TETE, graine + 3)
        r["conditions"][f"C1b_b{b}"] = {**mesure(predire_tete(tC1b, F_test0), yt, t1, t2), "pas_en_plus": PAS_TETE}
        # C2 : replay de la banque pendant la tâche 2 (même nombre de lots neufs que C0, lots de 112+16)
        m2 = copy.deepcopy(m1)
        pas_c2 = entrainer(m2, X[i2], Y[i2], EPOQUES, graine + 1, banque=(X[ib], Y[ib]))
        r["conditions"][f"C2_b{b}"] = {**mesure(predire(m2, Xt), yt, t1, t2), "pas_en_plus": pas_c2 - pas_c0}
        # C3 : C2 puis C1
        tC3 = regler_tete(m2.fc, traits(m2, X[i2]), Y[i2], traits(m2, X[ib]), Y[ib], PAS_TETE, graine + 2)
        r["conditions"][f"C3_b{b}"] = {**mesure(predire_tete(tC3, traits(m2, Xt)), yt, t1, t2),
                                       "pas_en_plus": pas_c2 - pas_c0 + PAS_TETE}
        r[f"octets_banque_b{b}"] = int(len(banques[b]) * 64 * 64 * 3)
        del m2

    # R : référence haute, 10 classes d'un coup
    mR = nouveau_modele(graine)
    entrainer(mR, X[ient], Y[ient], EPOQUES, graine + 4)
    r["conditions"]["R"] = {**mesure(predire(mR, Xt), yt, t1, t2), "pas_en_plus": None}

    a1 = r["A1"]["anciennes"]; a0 = r["conditions"]["C0"]["anciennes"]
    r["baisse_points"] = 100 * (a1 - a0)
    for k, v in r["conditions"].items():
        v["recuperation"] = juge_recuperation(v["anciennes"], a0, a1 - a0) if a1 - a0 > 0 else None
    r["duree_min"] = (time.time() - t0) / 60
    return r


def intervalle(valeurs, n=10_000):
    rng = np.random.default_rng(0); v = np.asarray(valeurs, float)
    moy = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def main():
    assert EMPREINTE_JUGE == EMPREINTE_ATTENDUE, f"juge modifié : {EMPREINTE_JUGE}"
    torch.backends.cudnn.benchmark = True
    x, y, noms, classes = charger_eurosat()
    ent, val, test = partager(y)
    X = ((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MOY) / ECART).to(DEV)
    Y = torch.from_numpy(y).long().to(DEV)
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
           "faux": FAUX, "empreinte_juge": EMPREINTE_JUGE, "classes": classes, "mesure_sur": "test",
           "reglages": {"epoques": EPOQUES, "pas_tete": PAS_TETE, "lot": LOT, "replay": [LOT_NEUF, LOT_BANQUE],
                        "taux": TAUX, "epoques_sonde": EPOQUES_SONDE}, "runs": []}
    fichier = os.path.join(SORTIE, "p12_phase0.json")
    plan = [(0, g) for g in GRAINES] + [(t, 0) for t in TIRAGES_EN_PLUS]
    for n, (tirage, graine) in enumerate(plan, 1):
        t1 = tirage_classes(tirage)
        print(f"\n=== Run {n}/{len(plan)} : tirage {tirage}, graine {graine}, tâche 1 = {[classes[c] for c in t1]}")
        r = un_run(X, Y, y, ent, test, t1, graine); r["tirage"] = tirage
        res["runs"].append(r)
        print(f"  A1={r['A1']['anciennes']:.3f}  baisse={r['baisse_points']:.1f} pts  durée={r['duree_min']:.1f} min")
        for k, v in r["conditions"].items():
            rec = "" if v["recuperation"] is None else f"  récup={100 * v['recuperation']:6.1f} %"
            print(f"  {k:8s} anciennes={v['anciennes']:.3f} nouvelles={v['nouvelles']:.3f} toutes={v['toutes']:.3f}{rec}")
        with open(fichier, "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)

    # ---------- Décision (règle écrite avant) ----------
    principaux = [r for r in res["runs"] if r["tirage"] == 0]
    synth = {}
    for k in principaux[0]["conditions"]:
        vals = [r["conditions"][k]["recuperation"] for r in principaux]
        if all(v is not None for v in vals):
            m_, lo, hi = intervalle(vals)
            synth[k] = {"recup_moyenne": m_, "ic95": [lo, hi], "valeurs": vals,
                        "anciennes_moy": float(np.mean([r["conditions"][k]["anciennes"] for r in principaux])),
                        "nouvelles_moy": float(np.mean([r["conditions"][k]["nouvelles"] for r in principaux]))}
    res["synthese_tirage0"] = synth
    baisses = [r["baisse_points"] for r in res["runs"]]
    valide = min(baisses) >= 15
    m_, lo, hi = synth["C3_b5"]["recup_moyenne"], *synth["C3_b5"]["ic95"]
    if not valide: verdict = "INVALIDE : baisse < 15 points, changer la suite de tâches, ne pas conclure"
    elif lo >= 0.80: verdict = "TROU FERMÉ (borne basse ≥ 80 %)"
    elif hi < 0.60: verdict = "TROU OUVERT (borne haute < 60 %)"
    else: verdict = "AMBIGU (entre 60 et 80 %) : regarder la banque de 10 et la sonde D, décider avec Axel"
    robust = {r["tirage"]: r["conditions"]["C3_b5"]["recuperation"] for r in res["runs"] if r["tirage"] != 0}
    def zone(v): return "fermé" if v >= 0.80 else ("ouvert" if v < 0.60 else "ambigu")
    res["robustesse_C3_b5"] = {str(k): v for k, v in robust.items()}
    res["robustesse_meme_conclusion"] = all(zone(v) == zone(m_) for v in robust.values())
    res["verdict"] = verdict
    with open(fichier, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)

    print("\n================ SYNTHÈSE (test, tirage 0, 5 graines) ================")
    print(f"Baisses (pts) : {[round(b, 1) for b in baisses]}")
    for k, s in synth.items():
        print(f"{k:8s} récup={100 * s['recup_moyenne']:6.1f} %  IC95=[{100 * s['ic95'][0]:6.1f} ; {100 * s['ic95'][1]:6.1f}]"
              f"  anciennes={s['anciennes_moy']:.3f}  nouvelles={s['nouvelles_moy']:.3f}")
    print("Robustesse C3_b5 (autres tirages) :", {k: round(100 * v, 1) for k, v in robust.items()},
          "| même conclusion :", res["robustesse_meme_conclusion"])
    print("VERDICT :", verdict)
    print("Fichier :", fichier)


if __name__ == "__main__":
    main()
