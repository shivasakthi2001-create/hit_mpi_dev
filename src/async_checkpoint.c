#include "turH.h"
#include "async_checkpoint.h"
// The writer receives a value snapshot of forcing controls and sampled
// histories together with each velocity snapshot, even while integration resumes.
#include "forcing_runtime.h"

#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#include <time.h>

#include <string>
#include <vector>

namespace {

const int TAG_COMMAND = 9100;
const int TAG_DATA_BASE = 9110;
const int TAG_ACK = 9120;
const size_t MAX_MPI_CHUNK = 64u * 1024u * 1024u;

enum command_type { COMMAND_CHECKPOINT = 1, COMMAND_STOP = 2 };

struct checkpoint_command {
  int command;
  int step;
  int reduced;
  int compute_size;
  int local_nx;
  int ny;
  int nz_complex;
  double time;
  double viscosity;
  // Match metadata to the captured step, rather than querying live controller
  // state later on a dedicated writer rank. No device pointers travel here.
  forcing_record forcing;
  char filename[512];
};

struct checkpoint_ack {
  int step;
  double write_seconds;
  double network_seconds;
  double disk_seconds;
};

struct checkpoint_metrics {
  double write_seconds;
  double network_seconds;
  double disk_seconds;
};

float2 *snapshot = NULL;
size_t snapshot_component_bytes = 0;
std::vector<MPI_Request> snapshot_requests;
bool checkpoint_pending = false;
bool pending_checkpoint_timed = false;
unsigned long long pending_checkpoint_bytes = 0;

struct x_partition {
  int count;
  int offset;
};

void fail(const char *message);

x_partition partition_x(int local_nx, int partitions, int index) {
  if (partitions <= 0 || index < 0 || index >= partitions ||
      partitions > local_nx)
    fail("invalid checkpoint x partition");
  const int base = local_nx / partitions;
  const int remainder = local_nx % partitions;
  x_partition result;
  result.count = base + (index < remainder ? 1 : 0);
  result.offset = index * base + (index < remainder ? index : remainder);
  return result;
}

void fail(const char *message) {
  fprintf(stderr, "Asynchronous checkpoint error on world rank %d: %s\n",
          HIT_WORLD_RANK, message);
  MPI_Abort(MPI_COMM_WORLD, 1);
  abort();
}

void check_hdf5(herr_t result, const char *operation) {
  if (result < 0) fail(operation);
}

double receive_component(void *buffer, size_t bytes, int source, int component) {
  const double start = MPI_Wtime();
  size_t offset = 0;
  while (offset < bytes) {
    const int count = (int)((bytes - offset) < MAX_MPI_CHUNK ?
                            (bytes - offset) : MAX_MPI_CHUNK);
    if (MPI_Recv((char *)buffer + offset, count, MPI_BYTE, source,
                 TAG_DATA_BASE + component, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE) != MPI_SUCCESS)
      fail("receive checkpoint data");
    offset += (size_t)count;
  }
  return MPI_Wtime() - start;
}

void send_component(void *buffer, size_t bytes, int component,
                    int destination) {
  size_t offset = 0;
  while (offset < bytes) {
    const int count = (int)((bytes - offset) < MAX_MPI_CHUNK ?
                            (bytes - offset) : MAX_MPI_CHUNK);
    MPI_Request request = MPI_REQUEST_NULL;
    if (MPI_Isend((char *)buffer + offset, count, MPI_BYTE,
                  destination, TAG_DATA_BASE + component,
                  MPI_COMM_WORLD, &request) != MPI_SUCCESS)
      fail("send checkpoint data");
    snapshot_requests.push_back(request);
    offset += (size_t)count;
  }
}

void receive_command(checkpoint_command *command) {
  int ready = 0;
  while (!ready) {
    if (MPI_Iprobe(0, TAG_COMMAND, MPI_COMM_WORLD, &ready,
                   MPI_STATUS_IGNORE) != MPI_SUCCESS)
      fail("probe for checkpoint command");
    if (!ready) {
      const struct timespec idle_wait = {0, 1000000};
      nanosleep(&idle_wait, NULL);
    }
  }
  if (MPI_Recv(command, sizeof(*command), MPI_BYTE, 0, TAG_COMMAND,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE) != MPI_SUCCESS)
    fail("receive checkpoint command");
}

hid_t create_field_dataset(hid_t file, const char *name, const hsize_t dims[3]) {
  hid_t space = H5Screate_simple(3, dims, NULL);
  if (space < 0) fail("create checkpoint dataspace");
  hid_t dataset = H5Dcreate2(file, name, H5T_NATIVE_FLOAT, space,
                             H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  check_hdf5(H5Sclose(space), "close checkpoint dataspace");
  if (dataset < 0) fail("create checkpoint dataset");
  return dataset;
}

void write_field_chunk(hid_t dataset, const float *buffer, int source,
                       const checkpoint_command &command) {
  const hsize_t memory_dims[3] = {(hsize_t)command.local_nx,
                                  (hsize_t)command.ny,
                                  (hsize_t)(2 * command.nz_complex)};
  const hsize_t start[3] = {(hsize_t)(source * command.local_nx), 0, 0};
  const hsize_t count[3] = {memory_dims[0], memory_dims[1], memory_dims[2]};
  hid_t memory = H5Screate_simple(3, memory_dims, NULL);
  hid_t file = H5Dget_space(dataset);
  if (memory < 0 || file < 0) fail("create checkpoint chunk spaces");
  check_hdf5(H5Sselect_hyperslab(file, H5S_SELECT_SET, start, NULL, count,
                                 NULL), "select checkpoint hyperslab");
  check_hdf5(H5Dwrite(dataset, H5T_NATIVE_FLOAT, memory, file, H5P_DEFAULT,
                      buffer), "write checkpoint hyperslab");
  check_hdf5(H5Sclose(memory), "close checkpoint memory space");
  check_hdf5(H5Sclose(file), "close checkpoint file space");
}

void write_scalar(hid_t file, const char *name, hid_t type, const void *value) {
  const hsize_t one[1] = {1};
  hid_t space = H5Screate_simple(1, one, NULL);
  hid_t dataset = H5Dcreate2(file, name, type, space, H5P_DEFAULT,
                             H5P_DEFAULT, H5P_DEFAULT);
  if (space < 0 || dataset < 0) fail("create checkpoint scalar");
  check_hdf5(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, value),
             "write checkpoint scalar");
  check_hdf5(H5Dclose(dataset), "close checkpoint scalar dataset");
  check_hdf5(H5Sclose(space), "close checkpoint scalar space");
}

checkpoint_metrics write_checkpoint_serial(const checkpoint_command &command) {
  const double start = MPI_Wtime();
  double network_seconds = 0.0;
  const size_t component_bytes =
      (size_t)command.local_nx * command.ny * command.nz_complex * sizeof(float2);
  std::vector<char> buffer(component_bytes);
  const std::string temporary = std::string(command.filename) + ".tmp";
  hid_t file = H5Fcreate(temporary.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT,
                         H5P_DEFAULT);
  if (file < 0) fail("create asynchronous checkpoint file");

  const hsize_t field_dims[3] = {
      (hsize_t)(command.local_nx * command.compute_size),
      (hsize_t)command.ny, (hsize_t)(2 * command.nz_complex)};
  hid_t datasets[3] = {-1, -1, -1};
  if (!command.reduced)
    datasets[0] = create_field_dataset(file, "u", field_dims);
  datasets[1] = create_field_dataset(file, "v", field_dims);
  datasets[2] = create_field_dataset(file, "w", field_dims);

  hid_t reduced_u = -1;
  if (command.reduced) {
    const hsize_t dims[2] = {(hsize_t)command.ny,
                             (hsize_t)(2 * command.nz_complex)};
    hid_t space = H5Screate_simple(2, dims, NULL);
    reduced_u = H5Dcreate2(file, "u_kx0", H5T_NATIVE_FLOAT, space,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (space < 0 || reduced_u < 0) fail("create reduced checkpoint dataset");
    check_hdf5(H5Sclose(space), "close reduced checkpoint space");
  }

  for (int source = 0; source < command.compute_size; ++source) {
    for (int component = 0; component < 3; ++component) {
      network_seconds +=
          receive_component(buffer.data(), component_bytes, source, component);
      if (component == 0 && command.reduced) {
        if (source == 0)
          check_hdf5(H5Dwrite(reduced_u, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL,
                              H5P_DEFAULT, buffer.data()),
                     "write reduced checkpoint plane");
      } else {
        write_field_chunk(datasets[component], (const float *)buffer.data(),
                          source, command);
      }
    }
  }

  for (int component = 0; component < 3; ++component)
    if (datasets[component] >= 0)
      check_hdf5(H5Dclose(datasets[component]), "close checkpoint dataset");
  if (reduced_u >= 0)
    check_hdf5(H5Dclose(reduced_u), "close reduced checkpoint dataset");
  const unsigned int step = (unsigned int)command.step;
  write_scalar(file, "time", H5T_NATIVE_DOUBLE, &command.time);
  write_scalar(file, "nu", H5T_NATIVE_DOUBLE, &command.viscosity);
  write_scalar(file, "n_file", H5T_NATIVE_UINT, &step);
  // Persist forcing seed/settings and sampled histories from this command.
  forcing_write_metadata(file,command.forcing);
  check_hdf5(H5Fclose(file), "close asynchronous checkpoint file");
  if (rename(temporary.c_str(), command.filename) != 0)
    fail("publish asynchronous checkpoint file");
  checkpoint_metrics result = {};
  result.write_seconds = MPI_Wtime() - start;
  result.network_seconds = network_seconds;
  result.disk_seconds = result.write_seconds - result.network_seconds;
  if (result.disk_seconds < 0.0) result.disk_seconds = 0.0;
  return result;
}

#ifdef H5_HAVE_PARALLEL
hid_t create_collective_transfer(void) {
  hid_t transfer = H5Pcreate(H5P_DATASET_XFER);
  if (transfer < 0) fail("create collective HDF5 transfer property");
  check_hdf5(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE),
             "enable collective HDF5 transfer");
  return transfer;
}

void write_parallel_field_chunk(hid_t dataset, const float *buffer,
                                int local_x_count, int global_x_offset,
                                const checkpoint_command &command) {
  const hsize_t memory_dims[3] = {(hsize_t)local_x_count,
                                  (hsize_t)command.ny,
                                  (hsize_t)(2 * command.nz_complex)};
  const hsize_t start[3] = {(hsize_t)global_x_offset, 0, 0};
  hid_t memory = H5Screate_simple(3, memory_dims, NULL);
  hid_t file = H5Dget_space(dataset);
  hid_t transfer = create_collective_transfer();
  if (memory < 0 || file < 0) fail("create parallel checkpoint spaces");
  check_hdf5(H5Sselect_hyperslab(file, H5S_SELECT_SET, start, NULL,
                                 memory_dims, NULL),
             "select parallel checkpoint hyperslab");
  check_hdf5(H5Dwrite(dataset, H5T_NATIVE_FLOAT, memory, file, transfer,
                      buffer), "write parallel checkpoint hyperslab");
  check_hdf5(H5Pclose(transfer), "close parallel checkpoint transfer");
  check_hdf5(H5Sclose(memory), "close parallel checkpoint memory space");
  check_hdf5(H5Sclose(file), "close parallel checkpoint file space");
}

void write_parallel_reduced_plane(hid_t dataset, const float *buffer,
                                  int io_rank,
                                  const checkpoint_command &command) {
  const hsize_t dims[2] = {(hsize_t)command.ny,
                           (hsize_t)(2 * command.nz_complex)};
  hid_t memory = H5Screate_simple(2, dims, NULL);
  hid_t file = H5Dget_space(dataset);
  hid_t transfer = create_collective_transfer();
  if (memory < 0 || file < 0) fail("create reduced parallel spaces");
  if (io_rank != 0) {
    check_hdf5(H5Sselect_none(memory), "select no reduced memory data");
    check_hdf5(H5Sselect_none(file), "select no reduced file data");
  }
  check_hdf5(H5Dwrite(dataset, H5T_NATIVE_FLOAT, memory, file, transfer,
                      buffer), "write parallel reduced checkpoint plane");
  check_hdf5(H5Pclose(transfer), "close reduced parallel transfer");
  check_hdf5(H5Sclose(memory), "close reduced parallel memory space");
  check_hdf5(H5Sclose(file), "close reduced parallel file space");
}

void write_parallel_scalar(hid_t file_id, const char *name, hid_t type,
                           const void *value, int io_rank) {
  const hsize_t one[1] = {1};
  hid_t creation_space = H5Screate_simple(1, one, NULL);
  if (creation_space < 0) fail("create parallel scalar space");
  hid_t dataset = H5Dcreate2(file_id, name, type, creation_space, H5P_DEFAULT,
                             H5P_DEFAULT, H5P_DEFAULT);
  if (dataset < 0) fail("create parallel scalar dataset");
  hid_t memory = H5Screate_simple(1, one, NULL);
  hid_t file = H5Dget_space(dataset);
  hid_t transfer = create_collective_transfer();
  if (memory < 0 || file < 0) fail("create parallel scalar transfer spaces");
  if (io_rank != 0) {
    check_hdf5(H5Sselect_none(memory), "select no scalar memory data");
    check_hdf5(H5Sselect_none(file), "select no scalar file data");
  }
  check_hdf5(H5Dwrite(dataset, type, memory, file, transfer, value),
             "write parallel checkpoint scalar");
  check_hdf5(H5Pclose(transfer), "close parallel scalar transfer");
  check_hdf5(H5Sclose(memory), "close parallel scalar memory space");
  check_hdf5(H5Sclose(file), "close parallel scalar file space");
  check_hdf5(H5Dclose(dataset), "close parallel scalar dataset");
  check_hdf5(H5Sclose(creation_space), "close parallel scalar creation space");
}

checkpoint_metrics write_checkpoint_parallel(const checkpoint_command &command) {
  const double start = MPI_Wtime();
  double network_seconds = 0.0;
  int io_rank = -1, io_size = 0;
  if (MPI_Comm_rank(IO_COMM, &io_rank) != MPI_SUCCESS ||
      MPI_Comm_size(IO_COMM, &io_size) != MPI_SUCCESS)
    fail("query I/O communicator");
  if (io_size <= 1 || io_size % command.compute_size != 0)
    fail("parallel checkpoint layout does not match compute ranks");

  const int writers_per_compute_rank = io_size / command.compute_size;
  const int owner_compute_rank = io_rank / writers_per_compute_rank;
  const int writer_index = io_rank % writers_per_compute_rank;
  const x_partition partition =
      partition_x(command.local_nx, writers_per_compute_rank, writer_index);
  const int global_x_offset =
      owner_compute_rank * command.local_nx + partition.offset;

  const size_t component_bytes =
      (size_t)partition.count * command.ny * command.nz_complex * sizeof(float2);
  std::vector<char> buffer(component_bytes);
  const std::string temporary = std::string(command.filename) + ".tmp";
  hid_t access = H5Pcreate(H5P_FILE_ACCESS);
  if (access < 0) fail("create parallel checkpoint file access");
  check_hdf5(H5Pset_fapl_mpio(access, IO_COMM, MPI_INFO_NULL),
             "enable parallel checkpoint file access");
  hid_t file = H5Fcreate(temporary.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access);
  check_hdf5(H5Pclose(access), "close parallel checkpoint file access");
  if (file < 0) fail("create parallel asynchronous checkpoint file");

  const hsize_t field_dims[3] = {
      (hsize_t)(command.local_nx * command.compute_size),
      (hsize_t)command.ny, (hsize_t)(2 * command.nz_complex)};
  hid_t datasets[3] = {-1, -1, -1};
  if (!command.reduced)
    datasets[0] = create_field_dataset(file, "u", field_dims);
  datasets[1] = create_field_dataset(file, "v", field_dims);
  datasets[2] = create_field_dataset(file, "w", field_dims);

  hid_t reduced_u = -1;
  if (command.reduced) {
    const hsize_t dims[2] = {(hsize_t)command.ny,
                             (hsize_t)(2 * command.nz_complex)};
    hid_t space = H5Screate_simple(2, dims, NULL);
    reduced_u = H5Dcreate2(file, "u_kx0", H5T_NATIVE_FLOAT, space,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (space < 0 || reduced_u < 0)
      fail("create parallel reduced checkpoint dataset");
    check_hdf5(H5Sclose(space), "close parallel reduced checkpoint space");
  }

  for (int component = 0; component < 3; ++component) {
    network_seconds += receive_component(buffer.data(), component_bytes,
                                         owner_compute_rank, component);
    if (component == 0 && command.reduced)
      write_parallel_reduced_plane(reduced_u, (const float *)buffer.data(),
                                   io_rank, command);
    else
      write_parallel_field_chunk(datasets[component],
                                 (const float *)buffer.data(), partition.count,
                                 global_x_offset, command);
  }

  for (int component = 0; component < 3; ++component)
    if (datasets[component] >= 0)
      check_hdf5(H5Dclose(datasets[component]),
                 "close parallel checkpoint dataset");
  if (reduced_u >= 0)
    check_hdf5(H5Dclose(reduced_u),
               "close parallel reduced checkpoint dataset");
  const unsigned int step = (unsigned int)command.step;
  write_parallel_scalar(file, "time", H5T_NATIVE_DOUBLE, &command.time,
                        io_rank);
  write_parallel_scalar(file, "nu", H5T_NATIVE_DOUBLE, &command.viscosity,
                        io_rank);
  write_parallel_scalar(file, "n_file", H5T_NATIVE_UINT, &step, io_rank);
  // Persist forcing seed/settings and sampled histories from this command.
  forcing_write_metadata(file,command.forcing);
  check_hdf5(H5Fclose(file), "close parallel asynchronous checkpoint file");
  if (MPI_Barrier(IO_COMM) != MPI_SUCCESS)
    fail("coordinate parallel checkpoint close");
  if (io_rank == 0 && rename(temporary.c_str(), command.filename) != 0)
    fail("publish parallel asynchronous checkpoint file");
  if (MPI_Barrier(IO_COMM) != MPI_SUCCESS)
    fail("coordinate parallel checkpoint publish");
  checkpoint_metrics result = {};
  result.write_seconds = MPI_Wtime() - start;
  result.network_seconds = network_seconds;
  result.disk_seconds = result.write_seconds - result.network_seconds;
  if (result.disk_seconds < 0.0) result.disk_seconds = 0.0;
  return result;
}
#endif

void wait_for_checkpoint(void) {
  if (!checkpoint_pending) return;
  checkpoint_ack ack = {};
  if (HIT_IO_RANKS == 1) {
    if (RANK == 0 &&
        MPI_Recv(&ack, sizeof(ack), MPI_BYTE, io_root_world_rank(), TAG_ACK,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE) != MPI_SUCCESS)
      fail("receive checkpoint completion");
  } else {
    const int count = writers_per_compute();
    checkpoint_ack writer_ack = {};
    for (int writer = 0; writer < count; ++writer) {
      if (MPI_Recv(&writer_ack, sizeof(writer_ack), MPI_BYTE,
                   io_world_rank_for_compute(RANK, writer), TAG_ACK,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE) != MPI_SUCCESS)
        fail("receive checkpoint shard completion");
      if (writer == 0) ack.step = writer_ack.step;
      if (writer_ack.step != ack.step)
        fail("checkpoint shard acknowledgements disagree");
      if (writer_ack.write_seconds > ack.write_seconds)
        ack.write_seconds = writer_ack.write_seconds;
      if (writer_ack.network_seconds > ack.network_seconds)
        ack.network_seconds = writer_ack.network_seconds;
      if (writer_ack.disk_seconds > ack.disk_seconds)
        ack.disk_seconds = writer_ack.disk_seconds;
    }
  }
  if (!snapshot_requests.empty() &&
      MPI_Waitall((int)snapshot_requests.size(), snapshot_requests.data(),
                  MPI_STATUSES_IGNORE) != MPI_SUCCESS)
    fail("complete checkpoint sends");
  if (HIT_IO_RANKS == 1) {
    if (MPI_Bcast(&ack, sizeof(ack), MPI_BYTE, 0, COMPUTE_COMM) != MPI_SUCCESS)
      fail("broadcast checkpoint completion");
  } else {
    double maximum_write_seconds = 0.0;
    if (MPI_Reduce(&ack.write_seconds, &maximum_write_seconds, 1, MPI_DOUBLE,
                   MPI_MAX, 0, COMPUTE_COMM) != MPI_SUCCESS)
      fail("reduce paired checkpoint duration");
    if (RANK == 0) ack.write_seconds = maximum_write_seconds;
  }
  if (RANK == 0)
    printf("\nAsynchronous checkpoint %d completed in %.3f seconds.\n",
           ack.step, ack.write_seconds);
  if (pending_checkpoint_timed && hit_timing_active()) {
    hit_timing_add(HIT_TIMER_CHECKPOINT_NETWORK, ack.network_seconds,
                   pending_checkpoint_bytes);
    hit_timing_add(HIT_TIMER_CHECKPOINT_DISK, ack.disk_seconds,
                   pending_checkpoint_bytes);
  }
  snapshot_requests.clear();
  checkpoint_pending = false;
  pending_checkpoint_timed = false;
  pending_checkpoint_bytes = 0;
}

}  // namespace

int async_checkpoint_enabled(void) { return HIT_IO_RANKS > 0; }

void async_checkpoint_submit(float2 *u, float2 *v, float2 *w, int step,
                             double time, const char *directory, int reduced) {
  if (!async_checkpoint_enabled() || !is_compute_rank())
    fail("submit called without a dedicated I/O rank");
  wait_for_checkpoint();

  const size_t component_bytes = (size_t)NXSIZE * NY * NZ * sizeof(float2);
  if (!snapshot) {
    snapshot_component_bytes = component_bytes;
    cudaCheck(cudaHostAlloc((void **)&snapshot, 3 * component_bytes,
                            cudaHostAllocPortable),
              "allocate asynchronous checkpoint buffer");
  }
  if (snapshot_component_bytes != component_bytes)
    fail("checkpoint field size changed");
  const bool capture_timed = hit_timing_active();
  const double capture_start = capture_timed ? hit_timing_now() : 0.0;
  cudaCheck(cudaMemcpy(snapshot, u, component_bytes, cudaMemcpyDeviceToHost),
            "snapshot checkpoint u");
  cudaCheck(cudaMemcpy(snapshot + component_bytes / sizeof(float2), v,
                       component_bytes, cudaMemcpyDeviceToHost),
            "snapshot checkpoint v");
  cudaCheck(cudaMemcpy(snapshot + 2 * component_bytes / sizeof(float2), w,
                       component_bytes, cudaMemcpyDeviceToHost),
            "snapshot checkpoint w");
  if (capture_timed)
    hit_timing_add(HIT_TIMER_CHECKPOINT_CAPTURE,
                   hit_timing_now() - capture_start,
                   3ull * (unsigned long long)component_bytes);

  checkpoint_command command = {};
  command.command = COMMAND_CHECKPOINT;
  command.step = step;
  command.reduced = reduced;
  command.compute_size = SIZE;
  command.local_nx = NXSIZE;
  command.ny = NY;
  command.nz_complex = NZ;
  command.time = time;
  command.viscosity = 1.0 / REYNOLDS;
  // Capture metadata with the velocity buffer before compute can advance.
  command.forcing = forcing_snapshot();
  const size_t directory_length = strlen(directory);
  const char *separator = directory_length && directory[directory_length - 1] != '/' &&
                                  directory[directory_length - 1] != '\\' ? "/" : "";
  char suffix[96];
  snprintf(suffix, sizeof(suffix), reduced ? "checkpoint.%08d.reduced.h5" :
                                            "checkpoint.%08d.h5", step);
  if (snprintf(command.filename, sizeof(command.filename), "%s%s%s", directory,
               separator, suffix) >= (int)sizeof(command.filename))
    fail("checkpoint path is too long");

  if (RANK == 0) {
    ensure_output_parent(command.filename);
    struct stat existing;
    if (stat(command.filename, &existing) == 0)
      fail("checkpoint already exists");
    for (int writer = 0; writer < HIT_IO_RANKS; ++writer)
      if (MPI_Send(&command, sizeof(command), MPI_BYTE,
                   compute_world_size() + writer, TAG_COMMAND,
                   MPI_COMM_WORLD) != MPI_SUCCESS)
        fail("send checkpoint command");
    printf("\nQueued asynchronous checkpoint: %s", command.filename);
  }
  if (MPI_Barrier(COMPUTE_COMM) != MPI_SUCCESS)
    fail("coordinate checkpoint submission");
  if (HIT_IO_RANKS == 1) {
    for (int component = 0; component < 3; ++component)
      send_component(snapshot + component * component_bytes / sizeof(float2),
                     component_bytes, component, io_root_world_rank());
  } else {
    const int count = writers_per_compute();
    for (int writer = 0; writer < count; ++writer) {
      const x_partition partition = partition_x(NXSIZE, count, writer);
      const size_t offset =
          (size_t)partition.offset * NY * NZ;
      const size_t bytes =
          (size_t)partition.count * NY * NZ * sizeof(float2);
      for (int component = 0; component < 3; ++component)
        send_component(snapshot + component * component_bytes / sizeof(float2) +
                           offset,
                       bytes, component,
                       io_world_rank_for_compute(RANK, writer));
    }
  }
  checkpoint_pending = true;
  pending_checkpoint_timed = capture_timed;
  pending_checkpoint_bytes = 3ull * (unsigned long long)component_bytes;
}

void async_checkpoint_wait_compute(void) {
  if (!is_compute_rank() || !async_checkpoint_enabled()) return;
  wait_for_checkpoint();
}

void async_checkpoint_finish_compute(void) {
  if (!is_compute_rank() || !async_checkpoint_enabled()) return;
  wait_for_checkpoint();
  if (MPI_Barrier(COMPUTE_COMM) != MPI_SUCCESS)
    fail("coordinate asynchronous checkpoint shutdown");
  if (RANK == 0) {
    checkpoint_command command = {};
    command.command = COMMAND_STOP;
    for (int writer = 0; writer < HIT_IO_RANKS; ++writer)
      if (MPI_Send(&command, sizeof(command), MPI_BYTE,
                   compute_world_size() + writer, TAG_COMMAND,
                   MPI_COMM_WORLD) != MPI_SUCCESS)
        fail("stop asynchronous checkpoint service");
  }
  if (snapshot) {
    cudaCheck(cudaFreeHost(snapshot), "free asynchronous checkpoint buffer");
    snapshot = NULL;
  }
}

void async_checkpoint_service(void) {
  if (is_compute_rank() || !async_checkpoint_enabled())
    fail("invalid asynchronous checkpoint service rank");
  int io_rank = -1, io_size = 0;
  if (MPI_Comm_rank(IO_COMM, &io_rank) != MPI_SUCCESS ||
      MPI_Comm_size(IO_COMM, &io_size) != MPI_SUCCESS)
    fail("query asynchronous checkpoint communicator");
  for (;;) {
    checkpoint_command command = {};
    receive_command(&command);
    if (command.command == COMMAND_STOP) break;
    if (command.command != COMMAND_CHECKPOINT)
      fail("unknown checkpoint command");
    checkpoint_metrics metrics = {};
#ifdef H5_HAVE_PARALLEL
    if (io_size > 1 && io_size % command.compute_size == 0)
      metrics = write_checkpoint_parallel(command);
    else
#endif
    if (io_size == 1)
      metrics = write_checkpoint_serial(command);
    else
      fail("paired writers require parallel HDF5");
    checkpoint_ack ack = {command.step, metrics.write_seconds,
                          metrics.network_seconds, metrics.disk_seconds};
    const int writers_per_compute_rank =
        io_size == 1 ? 1 : io_size / command.compute_size;
    const int destination =
        io_size == 1 ? 0 : io_rank / writers_per_compute_rank;
    if (MPI_Send(&ack, sizeof(ack), MPI_BYTE, destination, TAG_ACK,
                 MPI_COMM_WORLD) != MPI_SUCCESS)
      fail("send checkpoint completion");
  }
}
