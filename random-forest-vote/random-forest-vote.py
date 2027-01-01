def random_forest_vote(predictions: list) -> list:
    result = []
    for votes in zip(*predictions):        # votes for one sample
        classes = sorted(set(votes))       # smallest label first
        winner = max(classes, key=votes.count)
        result.append(winner)
    return result