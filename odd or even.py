from mpi4py import MPI
import time

def find_odd_even(numbers):
    """Classify numbers as odd or even."""
    odd = []
    even = []
    for n in numbers:
        if n % 2 == 0:
            even.append(n)
        else:
            odd.append(n)
    return odd, even

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    START = 1
    END = 1000
    total_numbers = list(range(START, END + 1))

    # Root process splits the work
    if rank == 0:
        print(f"\n{'='*55}")
        print(f"  Parallel Odd/Even Finder using MPI")
        print(f"  Range: {START} to {END} | Processes: {size}")
        print(f"{'='*55}\n")
        start_time = time.time()

        # Split range evenly across processes
        chunk_size = len(total_numbers) // size
        chunks = []
        for i in range(size):
            s = i * chunk_size
            e = s + chunk_size if i < size - 1 else len(total_numbers)
            chunks.append(total_numbers[s:e])

        for i, chunk in enumerate(chunks):
            print(f"  Process {i} → handles numbers {chunk[0]} to {chunk[-1]} ({len(chunk)} numbers)")
        print()
    else:
        chunks = None
        start_time = None

    # Scatter chunks to all processes
    local_chunk = comm.scatter(chunks, root=0)

    # Each process finds odd and even numbers in its chunk
    local_odd, local_even = find_odd_even(local_chunk)

    print(f"  [Process {rank}] Found {len(local_odd)} odd, {len(local_even)} even numbers")

    # Gather results back to root
    all_odd = comm.gather(local_odd, root=0)
    all_even = comm.gather(local_even, root=0)

    if rank == 0:
        # Flatten results
        final_odd = [n for sublist in all_odd for n in sublist]
        final_even = [n for sublist in all_even for n in sublist]
        elapsed = time.time() - start_time

        print(f"\n{'='*55}")
        print(f"  RESULTS")
        print(f"{'='*55}")
        print(f"  Total numbers checked : {END - START + 1}")
        print(f"  Total ODD  numbers    : {len(final_odd)}")
        print(f"  Total EVEN numbers    : {len(final_even)}")
        print(f"  Time taken            : {elapsed:.4f} seconds")
        print(f"{'='*55}")
        print(f"\n  First 10 Odd  numbers : {final_odd[:10]}")
        print(f"  First 10 Even numbers : {final_even[:10]}")
        print(f"\n  Last 10 Odd  numbers  : {final_odd[-10:]}")
        print(f"  Last 10 Even numbers  : {final_even[-10:]}")
        print(f"\n{'='*55}\n")

if __name__ == "__main__":
    main()