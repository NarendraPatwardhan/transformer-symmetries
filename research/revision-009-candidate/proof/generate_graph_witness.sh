#!/usr/bin/env bash
# Deterministic literal graph/witness generator. Lean independently checks
# the closure property, so the generator's reachability is not trusted.
set -euo pipefail
cd "$(dirname "$0")"
emit() {
  local name="$1" file="$2" cuts="$3"
  printf '/- Source %s SHA-256 %s -/\n' "$(basename "$file")" "$(sha256sum "$file" | cut -d' ' -f1)"
  awk -v name="$name" -v cuts="$cuts" '
    BEGIN {split(cuts,c," ");for(i in c) fixed[c[i]]=1}
    /^#/ || NF==0 {next}
    $1=="vertices" {if (vertices++) exit 2;for(i=2;i<=NF;i++){vs[++v]=$i;known[$i]=1}next}
    $1=="arrow" && NF==3 {src[++n]=$2;dst[n]=$3;next}
    {exit 2}
    END {
      if(vertices!=1)exit 2;
      for(i=1;i<=n;i++)if(!known[src[i]] || !known[dst[i]])exit 2;
      print "def " name "Vertices : List String := [";
      for(i=1;i<=v;i++)print "  \"" vs[i] "\"" (i<v?",":"");
      print "]";
      print "def " name "Edges : List Edge := [";
      for(i=1;i<=n;i++)print "  (\"" src[i] "\",\"" dst[i] "\")" (i<n?",":"");
      print "]";
      print "def " name "Fixed : List String := [";
      k=split(cuts,c," ");for(i=1;i<=k;i++)print "  \"" c[i] "\"" (i<k?",":"");
      print "]";
      seen["TrainingMaskSchedule"]=1;
      do {change=0;for(i=1;i<=n;i++)if(seen[src[i]]&&!fixed[dst[i]]&&!seen[dst[i]]){seen[dst[i]]=1;change=1}}while(change);
      print "def " name "Closure : List String := [";
      count=0;for(i=1;i<=v;i++)if(seen[vs[i]])count++;
      j=0;for(i=1;i<=v;i++)if(seen[vs[i]])print "  \"" vs[i] "\"" (++j<count?",":"");
      print "]";
    }
  ' "$file"
}
if [[ "${1:-}" == "--compiled" ]]; then
  printf 'import Model9GraphData\n\nnamespace Model9Graph\n'
  for step in 0 8 32 128; do
    emit "compiled$step" "exported/PairedResponse$step.admg" "TrainingMaskSchedule FrozenWeights$step EvaluationMaskSchedulePair EvalPanel TeacherChart"
  done
  emit compiledCross "exported/CrossChangeOff128.admg" "TrainingMaskSchedule FrozenWeights0 FrozenWeights128 EvaluationMaskSchedulePair EvalPanel TeacherChart"
else
printf 'import Std\n\nnamespace Model9Graph\n\nabbrev Edge := String × String\n\n'
emit native ../graph-model9-native-stencil.admg 'TrainingMaskSchedule FrozenWeights EvaluationMaskSchedule EvalPanel TeacherChart'
emit paired ../graph-model9-paired-response.admg 'TrainingMaskSchedule FrozenWeights EvaluationMaskSchedulePair EvalPanel TeacherChart'
emit cross ../graph-model9-crosschange-off.admg 'TrainingMaskSchedule FrozenWeights0 FrozenWeights128 EvaluationMaskSchedulePair EvalPanel TeacherChart'
fi
printf '\nend Model9Graph\n'
