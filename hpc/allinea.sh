#!/bin/bash
# Porta ~/tesi all'ultimo commit quando i risultati copiati in locale e
# committati esistono gia' qui come file non tracciati: git rifiuterebbe il
# pull. Li sposta in ~/bk, fa il pull, e confronta: se uno e' DIVERSO, la copia
# locale non era l'ultima e va guardata prima di cancellare ~/bk.
#
#   bash hpc/allinea.sh
set -uo pipefail
cd "${TESI:-$HOME/tesi}" || exit 1
git fetch -q
rm -rf ~/bk && mkdir -p ~/bk
for f in $(git diff --name-only --diff-filter=A HEAD origin/master); do
    [ -e "$f" ] && { mkdir -p ~/bk/"$(dirname "$f")"; mv "$f" ~/bk/"$f"; }
done
# file tracciati che i job hanno riscritto (dev_metrics.json): se coincidono gia'
# con la versione in arrivo, ripristinarli non perde nulla e sblocca il pull
for f in $(git diff --name-only); do
    git show origin/master:"$f" 2>/dev/null | cmp -s - "$f" && git checkout -- "$f"
done
git pull -q && git log --oneline -1
(cd ~/bk && find . -type f) | while read -r f; do
    cmp -s ~/bk/"$f" "$f" && echo "uguale $f" || echo "DIVERSO $f"
done
