"""
Implements the client bucketing algorithm.

Clients are primarly grouped based on estimated training time, while
accounting for class distribution imbalance. Using dynamic programming
to find an initial partition that minimizes the bucketing costs.

The buckets are then further refined through local search, allowing
client moves and swaps between adjacent buckets to further reduce the
total costs, with respect to bucket size constraints, and execution-time
similarity.
"""


import numpy as np
from dataclasses import dataclass


@dataclass 
class ClientProfile:
    cid: int
    time: float
    num_samples: int
    class_ratio: float



# ----------------------------------------------------------------------
#  Methods for bucket stats, bucket costs and total costs
# ----------------------------------------------------------------------
def bucket_stats(members, time, num_samples, positive_ratio, target):

    index = np.asarray(members)
    size = len(index)
    max_time = time[index].max()

    idle_frac = (size * max_time - time[index].sum()) / (size * max_time)
    positive_ratio_Bucket = (num_samples[index] * positive_ratio[index]).sum() / num_samples[index].sum()

    return size, max_time, idle_frac, positive_ratio_Bucket, abs(positive_ratio_Bucket - target)



def bucket_cost(members, time, num_samples, positive_ratio, lamda, target):
    size, _, idle_frac, _, imbalance = bucket_stats(members, time, num_samples, positive_ratio, target)
    return size * (idle_frac + lamda * imbalance)

def total_cost(buckets, time, num_samples, positive_ratio, lamda, target):
    return sum(bucket_cost(b, time, num_samples, positive_ratio, lamda, target) for b in buckets)


# ----------------------------------------------------------------------
#  Dynamic programming algorithm
# ----------------------------------------------------------------------
def bucketize(time, num_samples, positive_ratio, m_min, m_max, lam, target, drop_penalty, verbose=True):

    order = np.argsort(time)
    time_sorted, num_samples_sorted, positive_ratio_sorted = time[order], num_samples[order], positive_ratio[order]
    num_clients = len(time_sorted)

    cT = np.concatenate([[0], np.cumsum(time_sorted)])
    cN = np.concatenate([[0], np.cumsum(num_samples_sorted)]) 
    cNP = np.concatenate([[0], np.cumsum(num_samples_sorted * positive_ratio_sorted)])

    def cost(i, j):                                   
        size = j - i
        max_time = time_sorted[j - 1]
        idle_frac = (size * max_time - (cT[j] - cT[i])) / (size * max_time)
        positive_ratio_bucket = (cNP[j] - cNP[i]) / (cN[j] - cN[i])
        return size * (idle_frac + lam * abs(positive_ratio_bucket - target))

    INF = float("inf")
    dp = np.full(num_clients + 1, INF)
    dp[0] = 0.0
    back = np.zeros(num_clients + 1, dtype=int)

    # Find the minimum total cost by evaluating possible bucket sizes.
    for j in range(1, num_clients + 1):
        for s in range(m_min, min(m_max, j) + 1):
            c = dp[j - s] + cost(j - s, j)

            if c < dp[j]:
                dp[j], back[j] = c, j - s

        if drop_penalty is not None:
            c = dp[j - 1] + drop_penalty
            if c < dp[j]:
                dp[j], back[j] = c, -1

    if not np.isfinite(dp[num_clients]):
        raise SystemExit(
            f"No feasible partition of {num_clients} clients into buckets of size "
            f"[{m_min},{m_max}] without dropping. Widen the window or allow dropping.")

    if verbose:
        print(f"DP finished: optimal total cost = {dp[num_clients]:.4f}")

    buckets, dropped, j = [], [], num_clients
    while j > 0:
        if back[j] == -1:
            dropped.append(int(order[j - 1]))
            j -= 1
        else:
            buckets.append([int(x) for x in order[back[j]:j]])
            j = back[j]
    return buckets[::-1], dropped[::-1]



# ----------------------------------------------------------------------
#  Local Search with client moves and swaps between adjacent buckets.
# ----------------------------------------------------------------------
def refine(buckets, time, num_samples, positive_ratio, m_min, m_max, lamda, target, time_tol, passes, verbose=True):

    refined_buckets = [list(b) for b in buckets]

    def cost(bucket):
        return bucket_cost(bucket, time, num_samples, positive_ratio, lamda, target)

    def near(client, other_bucket):
        low, high = time[other_bucket].min(), time[other_bucket].max()
        tol = time_tol * high
        return low - tol <= time[client] <= high + tol

    for i in range(1, passes + 1):

        improved = False

        if verbose:
            print(f"\n--- refinement pass {i} ---")

        for j in range(len(refined_buckets) - 1):
            left_bucket, right_bucket = refined_buckets[j], refined_buckets[j + 1]
            base_cost = cost(left_bucket) + cost(right_bucket)
            best_gain, best_operation, desc = 1e-12, None, ""
        
            # Move a client from the left bucket to the right bucket
            if len(left_bucket) > m_min and len(right_bucket) < m_max:
                for client in left_bucket:
                    if near(client, right_bucket):
                        new_left = [x for x in left_bucket if x != client]
                        new_right = right_bucket + [client]

                        gain = base_cost - (cost(new_left) + cost(new_right))
                        if gain > best_gain:
                            best_gain, best_operation = gain, (new_left, new_right)
                            desc = f"MOVE client {client} (t={time[client]:.1f}) bucket {j} -> {j+1}"

            # Move a client from the right bucket to the left bucket
            if len(right_bucket) > m_min and len(left_bucket) < m_max:
                for client in right_bucket:
                    if near(client, left_bucket):
                        new_right = [x for x in right_bucket if x != client]
                        new_left = left_bucket + [client]
                        gain = base_cost - (cost(new_left) + cost(new_right))
                        if gain > best_gain:
                            best_gain, best_operation = gain, (new_left, new_right)
                            desc = f"MOVE client {client} (t={time[client]:.1f}) bucket {j+1} -> {j}"

            # Swap clients between the two buckets
            for left_client in left_bucket:
                if not near(left_client, right_bucket):
                    continue

                for right_client in right_bucket:
                    if not near(right_client, left_bucket):
                        continue

                    new_left = [x for x in left_bucket if x != left_client] + [right_client]
                    new_right = [x for x in right_bucket if x != right_client] + [left_client]
                    gain = base_cost - (cost(new_left) + cost(new_right))
                    if gain > best_gain:
                        best_gain, best_operation = gain, (new_left, new_right)
                        desc = (f"SWAP client {left_client} (t={time[left_client]:.1f}) in bucket {j} "
                                f"<-> client {right_client} (t={time[right_client]:.1f}) in bucket {j+1}")

            if best_operation:
                refined_buckets[j], refined_buckets[j + 1] = best_operation
                improved = True
                if verbose:
                    print(f"  buckets {j}/{j+1}: {desc}   (cost gain {best_gain:.4f})")
        if not improved:
            if verbose:
                print("  no improving change found, stopping early")
            break
    return refined_buckets



    