# Terminal d'analyse financière

Application web interactive qui donne en quelques secondes le **profil financier** et le **profil de risque** d'une entreprise cotée, et la compare à ses concurrents. Elle s'inspire des terminaux utilisés par les analystes (type Bloomberg), en version simplifiée et gratuite.

**Application en ligne :** *(lien à ajouter après le déploiement)*

---

## Objectif

Un analyste financier, un auditeur ou un risk manager doit pouvoir répondre rapidement à trois questions sur une entreprise :

1. **Est-elle performante ?** Croissance, marges, rentabilité.
2. **Est-elle solide ?** Endettement, liquidité.
3. **Son action est-elle risquée ?** Volatilité, sensibilité au marché, pertes extrêmes.

L'application rassemble ces réponses sur un seul écran, à partir du simple code boursier de l'entreprise.

## Fonctionnalités

| Onglet | Contenu |
|---|---|
| **Vue d'ensemble** | Cours, capitalisation, PER, dividende, évolution du cours comparée à l'indice, synthèse automatique des points forts et des points de vigilance |
| **Performance** | Chiffre d'affaires et résultat net, évolution des marges brute, opérationnelle et nette, ROE, croissance annuelle moyenne |
| **Solidité financière** | Dette nette, dette nette / EBITDA, dette / capitaux propres, ratio de liquidité, avec un diagnostic (solide, à surveiller, fragile) |
| **Risque boursier** | Rendement et volatilité annualisés, bêta, perte maximale historique (drawdown), VaR et Expected Shortfall à 95 % (méthode historique) |
| **Comparaison** | Tableau et graphique comparant l'entreprise à ses concurrents sur les principaux indicateurs |

## Méthodologie

- **Volatilité annualisée** = écart-type des rendements journaliers × √252
- **Bêta** = covariance(rendements de l'action, rendements de l'indice) / variance(rendements de l'indice)
- **Drawdown maximal** = plus forte baisse entre un sommet et un creux sur la période
- **VaR 95 % (1 jour)** = 5e percentile des rendements journaliers historiques
- **Expected Shortfall 95 %** = perte moyenne au-delà de la VaR
- **Dette nette** = dette totale − trésorerie
- Les seuils du diagnostic (par exemple dette nette / EBITDA > 3x = fragile) sont **indicatifs** et doivent être adaptés au secteur.

## Outils utilisés (100 % gratuits)

- **Python** : langage du projet
- **Streamlit** : interface web interactive
- **yfinance** : données de marché et états financiers (Yahoo Finance)
- **pandas / NumPy** : calculs financiers
- **Plotly** : graphiques interactifs
- **Streamlit Community Cloud** : hébergement gratuit de l'application

L'interface a été revue avec la méthode [unslop](https://github.com/heydamir/unslop) de Damir Sokolovsky (CC BY 4.0) : une seule couleur d'accent, des chiffres alignés et une hiérarchie claire des graphiques.

## Lancer l'application en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Exemples de codes à tester

`MC.PA` (LVMH) · `TTE.PA` (TotalEnergies) · `AIR.PA` (Airbus) · `BNP.PA` (BNP Paribas) · `SAN.PA` (Sanofi) · `AAPL` (Apple)

## Limites

- Données Yahoo Finance : gratuites mais parfois incomplètes ou retardées, et généralement limitées aux 4 derniers exercices pour les états financiers.
- Les ratios d'endettement classiques sont peu pertinents pour les banques et les assurances, dont le bilan fonctionne différemment.
- Projet à visée pédagogique : ne constitue pas un conseil en investissement.

---

*Projet personnel réalisé dans le cadre de mon MSc Finance & Risk Management (ISC Paris).*
