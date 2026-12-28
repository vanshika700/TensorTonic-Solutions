def canonical_preference_pairs(records):
    pairs = []
    for record in records:
        prompt_id = record["prompt_id"]
        # Create a sorted copy of candidates by ascending rank without mutating input
        sorted_candidates = sorted(record["candidates"], key=lambda c: c["rank"])
        n = len(sorted_candidates)
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append({
                    "prompt_id": prompt_id,
                    "winner_id": sorted_candidates[i]["id"],
                    "loser_id": sorted_candidates[j]["id"]
                })
    return {"pairs": pairs}
