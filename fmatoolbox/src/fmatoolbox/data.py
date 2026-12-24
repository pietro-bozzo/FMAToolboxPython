"""Functions to load data for a recording session"""

import numpy as np
import pathlib
import json
import copy
import scipy.io
import ast
import datetime
import traceback
import re
import fmatoolbox.exceptions
import collections
import xml.etree.ElementTree
import loky
from typing import Any, Callable
from os import PathLike


def parse_xml(session:str|PathLike[str]):
    """parse a session's .xml file

    Args:
        session:   path to session's .xml file
    """

    session = pathlib.Path(session).with_suffix(".xml")
    tree = xml.etree.ElementTree.parse(session)
    root = tree.getroot()

    # electrode group channels
    channels = []
    ad = root.find(".//anatomicalDescription")
    if ad is None:
        warnings.warn(f"anatomicalDescription not found in {session}")
    else:
        ch = ad.find("channelGroups")
        if ch is None:
            warnings.warn(f"anatomicalDescription/channelGroups not found in {session}")
        else:
            channels = [[int(c.text) for c in g.findall("channel")] for i, g in enumerate(ch.findall("group"))]

    # spike groups
    spike_groups = []
    sd = root.find(".//spikeDetection")
    if sd is None:
        warnings.warn(f"spikeDetection not found in {session}")
    else:
        ch = sd.find("channelGroups")
        if ch is None:
            warnings.warn(f"spikeDetection/channelGroups not found in {session}")
        else:
            spike_groups = np.arange(1, len(ch.findall("group"))+1)

    # parse decription for anatomical information
    anatomy = {"units": {}, "groups": {}}
    description = root.find(".//description").text
    MARKER = "@anatomy"
    start = description.find(MARKER + "{")
    if start != -1:
        obj, _ = json.JSONDecoder().raw_decode(description, start + len(MARKER))
        if not isinstance(obj, dict):
            warnings.warn(f"unable to parse @anatomy (not a JSON object) in {session}")
        else:
            values = list(obj.values())
            if all(isinstance(v, list) for v in values): # flat (also true for {})
                anatomy["units"] = obj; anatomy["groups"] = copy.deepcopy(obj)
            elif all(isinstance(v, dict) and all(isinstance(x, list) for x in v.values()) for v in values): # nested
                anatomy.update(obj)
            else: warnings.warn(f"unable to parse @anatomy (bad format) in {session}")

    return channels, spike_groups, anatomy


def load_spikesNEW(session:str|PathLike[str], output:str=None, anat_file:str=None, return_elec:bool=None, return_loc:bool=None, reload:bool=None):
    """load spikes for a session
    attemps to load spikes from the following formats (in this order): 1. KlustaKwik (.clu and .res), 2. CellExplorer (.cell_metrics.cellinfo.mat)

    Args:
        session:        path to session's .xml file, spike files must be in session folder
        output:         output type, either:
                        - 'dict', dictionary of spike times per unit, default
                        - 'compact', (:,2) array of [timestamps, unit ids]
                        - 'full', (:,2) array of [timestamps, electrode groups, clusters]
                        - 'groups', dict of {group: dict}, elements have keys 'spikes', 'units', 'mua'
                        - 'regions', dict of {region id: dict}, elements have keys 'spikes', 'e_group', 'mua'
        anat_file:      str = None, DESCRIBE
        return_elec:    if True, directly load CellExplorer files and return `electrodes`
        return_loc:     if True, directly load CellExplorer files and return `cluster_loc`
        reload:         if True, load original files, ignoring Regions/<basename>_spikes.npz backup (for `output` 'regions')

    output:
        spikes:         see `output`
        electrodes:     (n) float, optional, electrode id per unit
        cluster_loc:    (n) float, optional, index of max spike-amplitude cluster per unit
    """

    extra = return_elec or return_loc
    froot = pathlib.Path(session).with_suffix('')

    # in 'groups' mode, try loading
    spike_file = froot.parent / "Regions" / (froot.stem + "_spikes.npz")
    if output == "groups" and not reload and spike_file.exists():
        spike_npz = np.load(spike_file)
        spikes = {int(g[3:]): {"spikes": spike_npz[g]} for g in spike_npz.files if g.startswith("sp_")}
        for g in spikes:
            if f"un_{g}" in spike_npz.files: spikes[g]["units"] = spike_npz[f"un_{g}"]
            if f"mua_{g}" in spike_npz.files: spikes[g]["mua"] = spike_npz[f"mua_{g}"]
        if return_elec or return_loc:
            raise ValueError("'return_elec' and 'return_loc' are not implemented for 'reload' = False")

    else:
        load_ce = extra # load cell explorer files?
        if not load_ce: # try kk, fallback to cell explorer
            try:
                spikes = load_cluNEW(session, output=output, anat_file=anat_file)
                if output == "groups" and False: # NOT DONE FOR NOW
                    if not spike_file.parent.exists():
                        pathlib.Path.mkdir(spike_file.parent)
                    np.savez(spike_file, **{f'sp_{g}': s['spikes'] for g, s in spikes.items()},
                             **{f'un_{g}': s['units'] for g, s in spikes.items()},
                             **{f'mua_{g}': s['mua'] for g, s in spikes.items()})
            except:
                load_ce = True
        if load_ce:
            spikes = load_cellmetrics(session, output=output, anat_file=anat_file, return_extra=extra)
            if extra: spikes, electrode_id, cluster_loc = spikes
            out = (spikes, electrode_id, cluster_loc) # prepare tuple to return requested outputs
            return out[:2+return_loc:2-return_elec]

    return spikes


def load_cluNEW(session:str|PathLike[str], rate:float=None, output:str=None, anat_file:str=None):
    """load spikes for a session from .clu and .res files

    Args:
        session:      path to session's .xml file, spike files must be in session folder
        rate:         DESCRIBE
        output:       output type, either:
                      - 'dict', dictionary of spike times per unit + dictionary of mua times per group
                      - 'compact', (:,2) array of [spike time, unit id] + (:,2) array of [mua time, group]
                      - 'full', (:,2) array of [spike time, group, cluster] + (:,2) array of [mua time, group]
                      - 'groups', dict of {group: dict}, elements have keys 'spikes', 'units', 'mua'
                      - 'regions', dict of {region id: dict}, elements have keys 'spikes', 'e_group', 'mua'
        anat_file:    str = None, DESCRIBE

    Returns:
        spikes:       see `output`
        mua:          only for `output` = 'dict'
    """

    if output is None: output = 'dict'
    if output not in ('dict','compact','full','groups','regions'):
        raise ValueError("'output' must be 'dict', 'compact', 'full', 'groups', or 'regions'")

    froot = pathlib.Path(session).with_suffix('')
    # load sampling rate from .xml
    if rate is None:
        tree = xml.etree.ElementTree.parse(froot.with_suffix(".xml"))
        root = tree.getroot()
        rate = float(root.find(".//samplingRate").text)

    # load .res and .clu files
    res_files = {int(p.name[len(froot.name)+5:]): p for p in froot.parent.iterdir()
                 if p.is_file() and p.name.startswith(froot.name + '.res.') and p.name[len(froot.name)+5:].isdigit()}
    clu_files = {int(p.name[len(froot.name)+5:]): p for p in froot.parent.iterdir()
                 if p.is_file() and p.name.startswith(froot.name + '.clu.') and p.name[len(froot.name)+5:].isdigit()}
    res = {r: np.loadtxt(res_files[r], comments='%', delimiter=',') for r in res_files}
    clu = {c: np.loadtxt(clu_files[c], comments='%', delimiter=',') for c in clu_files}

    # create valid spike groups (i.e., electrodes where .res and .clu files have compatible length)
    groups = np.sort(list(res.keys()))
    clu_spikes = {}
    clu_mua = {}
    for group in groups:
        if group in res and group in clu and len(res[group]) == len(clu[group])-1:
            times = res[group] / rate; cid = clu[group][1:]
            ok = (cid != 0) & (cid != 1) # remove artifacts and MUA
            clu_spikes[int(group)] = np.column_stack((times[ok], np.full(ok.sum(),group), cid[ok])) # rows: t, group, cluster
            ok = cid == 1 # just MUA
            clu_mua[int(group)] = np.column_stack((times[ok], np.full(ok.sum(),group))) # rows: t, group
    if not clu_spikes:
        raise FileNotFoundError('no valid .res or .clu file found')

    if output == 'dict':
        # loop through groups, find all units, add to dict
        spikes = {}
        id = 0
        for group in clu_spikes:
            units, idx = np.unique(clu_spikes[group][:,1:], axis=0, return_inverse=True)
            for u in range(len(units)):
                spikes[id] = clu_spikes[group][idx==u,0]
                id += 1
        mua = {m: clu_mua[m][:,0] for m in clu_mua}

    elif output == 'compact':
        # concatenate all values in spikes, use unique for ids
        spikes = np.concatenate(tuple(clu_spikes.values()), axis=0)
        units, idx = np.unique(spikes[:,1:], axis=0, return_inverse=True)
        spikes = np.stack((spikes[:,0],idx), axis=1)
        spikes = spikes[spikes[:,0].argsort()]
        mua = np.concatenate(tuple(clu_mua.values()), axis=0)
        mua = mua[mua[:,0].argsort()]

    elif output == 'full':
        spikes = np.concatenate(tuple(clu_spikes.values()),axis=0)
        spikes = spikes[spikes[:,0].argsort()]
        mua = np.concatenate(tuple(clu_mua.values()), axis=0)
        mua = mua[mua[:,0].argsort()]

    elif output == 'groups':
        spikes = {g: {} for g in clu_spikes}
        unit_count = 0
        for g in spikes:
            s = clu_spikes[g] # EXTRA USELESS WORK WITH 2 COLUMN s
            u, idx = np.unique(s[:,1:], axis=0, return_inverse=True) # label units
            spikes[g]['spikes'] = np.column_stack((s[:,0], idx+unit_count))
            spikes[g]['units'] = np.arange(unit_count, unit_count+len(u))
            unit_count = unit_count + len(u)
            if g in clu_mua:
                spikes[g]['mua'] = clu_mua[g]
        return spikes

    else:
        if anat_file is None:
            raise ValueError("'anat_file' must be provided when 'output' = 'regions'")
        anat = loadAnatomyFile(anat_file)
        anat = anat[anat['rat'] == int(froot.stem[3:6])] # keep rat of interest, deduced from file name
        reg_ids = np.unique(anat['region']).tolist()
        spikes = {id: {} for id in reg_ids}
        unit_count = 0
        for id in reg_ids:
            spikes[id]['e_group'] = {g: [] for g in np.unique(anat[anat['region'] == id]['electrode'])}
            # spikes
            sp = []
            for electrode in spikes[id]['e_group']:
                if electrode in clu_spikes:
                    # label units
                    s = clu_spikes[electrode]
                    u, idx = np.unique(s[:,1:], axis=0, return_inverse=True)
                    sp.append(np.stack((s[:,0],idx+unit_count),axis=1))
                    spikes[id]['e_group'][electrode] = np.arange(unit_count,unit_count+len(u))
                    unit_count = unit_count + len(u)
            if len(sp):
                sp = np.concatenate(sp)
                spikes[id]['spikes'] = sp[sp[:,0].argsort()] # sort by time
            else:
                spikes[id]['spikes'] = np.array(sp, ndmin=2)
            # mua
            mua = [clu_mua[electrode] for electrode in spikes[id]['e_group'] if electrode in clu_mua]
            if len(mua):
                mua = np.concatenate(mua)
                spikes[id]['mua'] = mua[mua[:,0].argsort()] # sort by time
            else:
                spikes[id]['mua'] = np.array(mua, ndmin=2)
        return spikes

    return spikes, mua


def load_spikes(session:str|PathLike[str], output:str=None, anat_file:str=None, return_elec:bool=None, return_loc:bool=None, reload:bool=None):
    """load spikes for a session
    attemps to load spikes from the following formats (in this order): 1. KlustaKwik (.clu and .res), 2. CellExplorer (.cell_metrics.cellinfo.mat)

    Args:
        session:        path to session's .xml file, spike files must be in session folder
        output:         output type, either:
                        - 'dict', dictionary of spike times per unit
                        - 'compact', (:,2) array of [timestamps, unit ids]
                        - 'full', (:,2) array of [timestamps, electrode groups, clusters]
                        - 'regions', dict of {region id: dict}, entries are {'spikes': region spikes, 'units': region units}
        anat_file:      str = None, DESCRIBE
        return_elec:    if True, directly load CellExplorer files and return `electrodes`
        return_loc:     if True, directly load CellExplorer files and return `cluster_loc`
        reload:         if True, load original files, ignoring Regions/<basename>_spikes.npz backup (for `output` 'regions')

    output:
        spikes:         see `output`
        electrodes:     (n) float, optional, electrode id per unit
        cluster_loc:    (n) float, optional, index of max spike-amplitude cluster per unit
    """

    if output is None: output = 'dict'
    extra = return_elec or return_loc
    froot = pathlib.Path(session).with_suffix('')

    # in 'regions' mode, try loading
    spike_file = froot.parent / "Regions" / (froot.stem + "_spikes.npz")
    if output == "regions" and not reload and spike_file.exists():
        spikes = loadRegionSpikes(spike_file)
        if return_elec or return_loc:
            raise ValueError("'return_elec' and 'return_loc' are not implemented for 'reload' = False")

    else:
        load_ce = extra # load cell explorer files?
        if not load_ce: # try kk, fallback to cell explorer
            try:
                spikes = load_clu(session, output=output, anat_file=anat_file)
                if output == "regions": saveRegionSpikes(spike_file, spikes)
            except:
                load_ce = True
        if load_ce:
            spikes = load_cellmetrics(session, output=output, anat_file=anat_file, return_extra=extra)
            if extra: spikes, electrode_id, cluster_loc = spikes
            out = (spikes, electrode_id, cluster_loc) # prepare tuple to return requested outputs
            return out[:2+return_loc:2-return_elec]

    return spikes


def load_clu(session:str|PathLike[str], rate:float=None, output:str=None, anat_file:str=None):
    """load spikes for a session from .clu and .res files

    Args:
        session:      path to session's .xml file, spike files must be in session folder
        rate:         DESCRIBE
        output:       output type, either:
                      - 'dict', dictionary of spike times per unit + dictionary of mua times per group
                      - 'compact', (:,2) array of [spike time, unit id] + (:,2) array of [mua time, group]
                      - 'full', (:,2) array of [spike time, group, cluster] + (:,2) array of [mua time, group]
                      - 'regions', dict of {region id: dict}, elements have keys 'spikes', 'e_group', 'mua'
        anat_file:    str = None, DESCRIBE

    Returns:
        spikes:       see `output`
        mua:          only for `output` = 'dict'
    """

    if output is None: output = 'dict'
    if output not in ('dict','compact','full','regions'):
        raise ValueError("'output' must be 'dict', 'compact', 'full', or 'regions'")

    froot = pathlib.Path(session).with_suffix('')
    # load sampling rate from .xml
    if rate is None:
        tree = xml.etree.ElementTree.parse(froot.with_suffix(".xml"))
        root = tree.getroot()
        rate = float(root.find(".//samplingRate").text)

    # load .res and .clu files
    res_files = {int(p.name[len(froot.name)+5:]): p for p in froot.parent.iterdir()
                 if p.is_file() and p.name.startswith(froot.name + '.res.') and p.name[len(froot.name)+5:].isdigit()}
    clu_files = {int(p.name[len(froot.name)+5:]): p for p in froot.parent.iterdir()
                 if p.is_file() and p.name.startswith(froot.name + '.clu.') and p.name[len(froot.name)+5:].isdigit()}
    res = {r: np.loadtxt(res_files[r],comments='%',delimiter=',') for r in res_files}
    clu = {c: np.loadtxt(clu_files[c],comments='%',delimiter=',') for c in clu_files}

    # create valid spike groups (i.e., electrodes where .res and .clu files have compatible length)
    groups = np.sort(list(res.keys()))
    clu_spikes = {}
    clu_mua = {}
    for group in groups:
        if group in res and group in clu and len(res[group]) == len(clu[group])-1:
            times = res[group] / rate; cid = clu[group][1:]
            ok = (cid != 0) & (cid != 1) # remove artifacts and MUA
            clu_spikes[int(group)] = np.column_stack((times[ok], np.full(ok.sum(),group), cid[ok])) # rows: t, group, cluster
            ok = cid == 1 # just MUA
            clu_mua[int(group)] = np.column_stack((times[ok], np.full(ok.sum(),group))) # rows: t, group
    if not clu_spikes:
        raise FileNotFoundError('no valid .res or .clu file found')

    if output == 'dict':
        # loop through groups, find all units, add to dict
        spikes = {}
        id = 0
        for group in clu_spikes:
            units, idx = np.unique(clu_spikes[group][:,1:], axis=0, return_inverse=True)
            for u in range(len(units)):
                spikes[id] = clu_spikes[group][idx==u,0]
                id += 1
        mua = {m: clu_mua[m][:,0] for m in clu_mua}

    elif output == 'compact':
        # concatenate all values in spikes, use unique for ids
        spikes = np.concatenate(tuple(clu_spikes.values()), axis=0)
        units, idx = np.unique(spikes[:,1:], axis=0, return_inverse=True)
        spikes = np.stack((spikes[:,0],idx), axis=1)
        spikes = spikes[spikes[:,0].argsort()]
        mua = np.concatenate(tuple(clu_mua.values()), axis=0)
        mua = mua[mua[:,0].argsort()]

    elif output == 'full':
        spikes = np.concatenate(tuple(clu_spikes.values()),axis=0)
        spikes = spikes[spikes[:,0].argsort()]
        mua = np.concatenate(tuple(clu_mua.values()), axis=0)
        mua = mua[mua[:,0].argsort()]

    else:
        if anat_file is None:
            raise ValueError("'anat_file' must be provided when 'output' = 'regions'")
        anat = loadAnatomyFile(anat_file)
        anat = anat[anat['rat'] == int(froot.stem[3:6])] # keep rat of interest, deduced from file name
        reg_ids = np.unique(anat['region']).tolist()
        spikes = {id: {} for id in reg_ids}
        unit_count = 0
        for id in reg_ids:
            spikes[id]['e_group'] = {g: [] for g in np.unique(anat[anat['region'] == id]['electrode'])}
            # spikes
            sp = []
            for electrode in spikes[id]['e_group']:
                if electrode in clu_spikes:
                    # label units
                    s = clu_spikes[electrode]
                    u, idx = np.unique(s[:,1:], axis=0, return_inverse=True)
                    sp.append(np.stack((s[:,0],idx+unit_count),axis=1))
                    spikes[id]['e_group'][electrode] = np.arange(unit_count,unit_count+len(u))
                    unit_count = unit_count + len(u)
            if len(sp):
                sp = np.concatenate(sp)
                spikes[id]['spikes'] = sp[sp[:,0].argsort()] # sort by time
            else:
                spikes[id]['spikes'] = np.array(sp, ndmin=2)
            # mua
            mua = [clu_mua[electrode] for electrode in spikes[id]['e_group'] if electrode in clu_mua]
            if len(mua):
                mua = np.concatenate(mua)
                spikes[id]['mua'] = mua[mua[:,0].argsort()] # sort by time
            else:
                spikes[id]['mua'] = np.array(mua, ndmin=2)
        return spikes

    return spikes, mua


def load_cellmetrics(session:str|PathLike[str], output:str=None, anat_file:str=None, return_extra:bool=None):

    if output is None: output = 'dict'
    if output not in ('dict','compact','full','regions'):
        raise ValueError("'output' must be 'dict', 'compact', 'full', or 'regions'")

    file_root = pathlib.Path(session).with_suffix('')

    # load .cell_metrics.cellinfo.mat file only if necessary
    if output != 'regions' or return_extra:
        cell_metrics_file = file_root.with_suffix('.cell_metrics.cellinfo.mat')
        if not cell_metrics_file.exists():
            raise FileNotFoundError(f'{cell_metrics_file} not found')

        data = scipy.io.loadmat(cell_metrics_file,simplify_cells=True)['cell_metrics']
        unit_id = data['UID'] - 1
        electrode_id = data['electrodeGroup'] # starts at 1
        # starts from 0 CHECK WITH CLUSTER LOC, there's also maxWaveformChannelOrder, there's also Putative cell type!!
        cluster_loc = data['maxWaveformCh']
        spikes = data['spikes']['times']

    if output == 'dict':
        spikes = dict(zip(unit_id, spikes))

    elif output == 'compact':
        ids = np.repeat(unit_id, [len(s) for s in spikes])
        spikes = np.stack((np.concatenate(spikes),ids), axis=1)
        spikes = spikes[spikes[:, 0].argsort()]

    elif output == 'full':
        electrodes = np.repeat(electrode_id, [len(s) for s in spikes])
        cluster_id = data['cluID']  # min is 2, as 0 and 1 are excluded clusters?
        clusters = np.repeat(cluster_id, [len(s) for s in spikes])
        spikes = np.stack((np.concatenate(spikes), electrodes, clusters), axis=1)
        spikes = spikes[spikes[:, 0].argsort()]

    else:
        spikes_dict = dict(zip(unit_id, spikes))
        if anat_file is None:
            raise ValueError("'anat_file' must be provided when 'output' = 'regions'")
        anat = loadAnatomyFile(anat_file)
        anat = anat[anat['rat'] == int(file_root.stem[3:6])] # keep rat of interest, deduced from file name
        ids = np.unique(anat['region'])
        spikes = {str(id): {} for id in ids}
        for id in ids:
            spikes[id]['e_group'] = {g: [] for g in np.unique(anat[anat['region'] == id]['electrode'])}
            s = []
            for electrode in spikes[id]['e_group']:
                electrode_units = unit_id[electrode_id == electrode]
                spikes[id]['e_group'][electrode] = electrode_units
                for unit in electrode_units:
                    s.append(np.array([spikes_dict[unit], [unit] * spikes_dict[unit].size]).T)
            # assing spikes, sorted by time
            if len(s):
                s = np.concatenate(s)
                spikes[id]['spikes'] = s[s[:,0].argsort()]
            else:
                spikes[id]['spikes'] = np.empty((0,2))

    if return_extra:
        return spikes, electrode_id, cluster_loc
    return spikes


def loadAnatomyFile(file_path:str|PathLike[str]):
    """load .anat file, whose columns must be [rat, electrode, brain region] (comma separated)

    Args:
        file_path:    file, path to .anat file
    """

    return np.genfromtxt(file_path,delimiter=",",comments="%",dtype=[("rat",int),("electrode",int),("region","U50")])


def loadRegionSpikes(file:str|PathLike[str]):
    spike_npz = np.load(file)
    spikes = {r[3:]: {'spikes': spike_npz[r]} for r in spike_npz.files if r.startswith('sp_')}
    for reg in spikes:
        spikes[reg]['e_group'] = {int(r.rsplit('_',1)[-1]) : spike_npz[r] for r in spike_npz.files if r.startswith(f'un_{reg}')}
        if f'mua_{reg}' in spike_npz.files:
            spikes[reg]['mua'] = spike_npz[f'mua_{reg}']

    return spikes


def saveRegionSpikes(file:str|PathLike[str], spikes):
    file = pathlib.Path(file)
    if not file.parent.exists():
        pathlib.Path.mkdir(file.parent)
    np.savez(file, **{f'sp_{r}': s['spikes'] for r, s in spikes.items()},
                   **{f'un_{r}_{g}': units for r, s in spikes.items() for g, units in s['e_group'].items()},
                   **{f'mua_{r}': s['mua'] for r, s in spikes.items()})

    return


def loadEventFile(filename:str|PathLike[str], compact:bool=None):
    """load an event file, accepted formats:
    - .npy: each column of the array is returned as a value in `events` (single event)
    - .npz: each array of the archive is returned as an event in `events`
    - .mat: DESCRIBE
    - .evt: text file where each line must have format 'beginning of basename_event1_1' or 'end of basename_event1_1'
    - other extensions: interpreted as text files, as produced by ``saveEvent``

    Args:
        filename:   file to read
        compact:    if True, for .npz files, return a single event instead of a dict of events, for .evt files, return a
                    compact dictionary; ignored otherwise, defaults to True

    Returns:
        events:     either a single event (a dict) or a dict of events (a dict of dict)
                    in general, an event is a dict of type {'name': 1d np array}
    """

    if compact is None: compact = True
    def event_dict(data, columns=None):
        if columns is None: columns = ['col0'] if data.ndim == 1 else [f'col{i}' for i in range(data.shape[1])]
        return {columns[0]: data} if data.ndim == 1 else {columns[i]: data[:,i] for i in range(data.shape[1])}

    filename = pathlib.Path(filename)
    format = filename.suffix
    match format:

        # 1. npy file
        case '.npy':
            events = event_dict(np.load(filename))

        # 2. npz file
        case '.npz':
            with np.load(filename) as data:
                events = dict(data) if compact else {d: event_dict(data[d]) for d in data}

        # 3. MATLAB's mat file
        case '.mat':
            name = filename.name.removesuffix(".events.mat").rsplit(".",1)[-1]
            events = {name: scipy.io.loadmat(filename, simplify_cells=True)[name]}

        # 4. evt file (retrocompatibility)
        case '.evt':
            with open(filename,'r') as f:
                lines = f.read().splitlines()

            # extract first non-whitespace token
            times = [line.split()[0] for line in lines]
            times = np.array([float(t) / 1000.0 for t in times]) # convert to seconds

            # remove first token and following whitespace
            descriptions = []
            for line in lines:
                parts = line.split(maxsplit=1)
                descriptions.append(parts[1] if len(parts) > 1 else '')

            if compact:
                # group by events, description is of type 'beginning of basename_event1' or 'beginning of basename_event1_1'
                events = {}
                for t, d in zip(times,descriptions):
                    if " of " not in d:
                        raise fmatoolbox.exceptions.FileFormatError(f"Unexpected format: '{d}'")
                    phase, full_id = d.split(" of ",1)
                    phase = phase.strip()
                    full_id = full_id.strip()
                    # remove trailing 'bis' and '_1'
                    if full_id.endswith('bis'):
                        full_id = full_id[:-3]
                    parts = full_id.split('_')
                    try:
                        if parts[-1].isdigit():
                            part = parts[-2]
                        else:
                            part = parts[-1]
                    except:
                        raise ValueError(f"Invalid event ID format: '{full_id}'")
                    event_id = part
                    # concatenate values
                    if event_id in events:
                        if phase in events[event_id]:
                            events[event_id][phase].append(t)
                        else:
                            events[event_id][phase] = [t]
                    else:
                        events[event_id] = {phase : [t]}
            else:
                events = {'time':times, 'description':descriptions}

        # 5. text file
        case _:
            data = np.loadtxt(filename, comments='%', delimiter=',', ndmin=2)
            # try reading column names from header
            columns = [f'col{i}' for i in range(data.shape[1])]
            with filename.open('r') as f:
                for line in f:
                    line = line.strip()
                    if not line.startswith('%'):
                        break
                    line = line.removeprefix('%').strip()
                    if line.startswith('columns:'):
                        for i, c in enumerate(line.removeprefix('columns:').split(',')):
                            columns[i] = c.strip()
            events = {columns[i]: data[:,i] for i in range(data.shape[1])}

    return events


def loadEvents(session:str|PathLike[str], extra:str|list[str]):
    """load event files for a session

    Args:
        session:    path to session's .xml file, event files must be in session folder
        extra:      (:) string, extensions of other event files named <basename>.extra[i] to load,
                    can be 'subdir/extension' to load '.../basename/subdir/basename.extension'

    Returns:
        events:     dict, keys are event names
        cat_names:  (:) string, names of events contained in <basename>.cat.evt
    """

    session = pathlib.Path(session)
    file_root = session.parent
    # accept single string input
    if isinstance(extra, str):
        extra = [extra]

    # load all *.evt files
    events = {}
    cat_names = []
    for file in file_root.glob("*.evt"):
        try:
            events.update(loadEventFile(file, compact=True))
        except fmatoolbox.exceptions.FileFormatError:
            pass
        if str(file)[-8:] == '.cat.evt':
            cat_names = list(events.keys())

    # load other file types         TO DO: add npy support, use loadEventFile for mat files as well
    for extension in extra:
        # handle subfolders, e.g., 'subfolder/name'
        e = pathlib.Path(extension).name
        p = pathlib.Path(extension).parent
        this_froot = file_root / p / session.stem
        if this_froot.with_suffix(f'.{e}.npz').exists():
            # load .npz file
            _e = loadEventFile(this_froot.with_suffix(f'.{e}.npz'), compact=False)
            events.update(_e)
        elif this_froot.with_suffix(f'.{e}.events.mat').exists():
            # load .events.mat file
            events[e] = scipy.io.loadmat(this_froot.with_suffix(f'.{e}.events.mat'),simplify_cells=True)[e]
        else:
            # load text file
            events[e] = loadEventFile(this_froot.with_suffix(f'.{e}'))

    return events, cat_names


def saveEvent(session:str|PathLike[str], format:str, data, columns=None, name=None):
    """save an event in standard FMAT format

    Args:
        session:    path to session's .xml file, along which the event file will be created
        format:     format of event file, parsed as <subdirs>/<name>.<format>, where <subdirs> and <name> are optional, e.g.,
                    - 'sleep.npy' gives name='sleep', format='npy'
                    - 'units/firing.wake' gives subdirs='units', name='firing', format='wake'
                    accepted formats are:
                    - 'npy': DESCRIBE
                    - 'npz': DESCRIBE
                    - a different str, to save the event as a text file named <basename>.<format>, prepending a metadata header
                      in this case, `data` must be an array whose columns represent different quantities; if 1d, interpreted as one column
        data:       array to save; for npz format, must be a dict of {'name': array}
        columns:    names of columns of `data`, mandatory for text formats, ignored otherwise
        name:       event name used to construct the output file name, ignored for text formats, mandatory otherwise

    Examples:
        # save <basename>.sleep in text format containing two events: 'onset' and 'offset'
        saveEvent(session, 'sleep', [[1,2]], columns=['onset','offset'])

        # save the same as <basename>.sleep.npz
        saveEvent(session, 'npz', {'onset':[1,2], 'offset':[1.5,3]}, name='sleep')
        # or
        saveEvent(session, 'sleep.npz', {'onset':[1,2], 'offset':[1.5,3]})

        # save the same file in subdirectory 'new' within the session
        saveEvent(session, 'new/sleep.npz', {'onset':[1,2], 'offset':[1.5,3]})
    """

    # parse format
    subdirs, _, filename = format.rpartition('/')
    name, dot, format = filename.rpartition('.')
    if not dot:
        name, format = '', filename
    session = pathlib.Path(session)
    froot = session.parent / subdirs / session.stem

    if format == 'npy' or format == 'npz':
        if not name:
            raise ValueError(f"'name' must be specified for {format} format")
        fname = froot.with_suffix(f'.{name}.{format}')
        np.save(fname, data) if format == 'npy' else np.savez(fname, **data)

    else:
        if columns is None:
            raise ValueError("'columns' must be specified for text formats")
        fname = froot.with_suffix(f'.{format}')
        np.savetxt(fname, data, delimiter=',', header=f" columns: {', '.join(columns)}", comments="%")

    return


def loadSpikeWaveforms(session:str|PathLike[str]):

    file_root = pathlib.Path(session).with_suffix('')
    data = scipy.io.loadmat(file_root.with_suffix('.cell_metrics.cellinfo.mat'),simplify_cells=True)['cell_metrics']
    waveforms = data['waveforms']
    # INSPECT struct TO FIND OUTPUT
    print('implement!')

    return


def loadWideband(session:str|PathLike[str], lfp:bool=None, dtype=None, channels=None, intervals=None, skip:int=None,
                 cat:bool=None, trim:bool=None):
    """load wideband data for a session, which is organized in records: chunks of data containing one sample for each channel

    Args:
        session:     path to session's .xml file, .dat file must be in session folder
        lfp:         if True, load .lfp file (a downsampled and filtered version of raw data) instead of .dat
        dtype:       data type encoded in the .dat file, default np.int16
        channels:    (:,) int = None, channels to load, if None, load all channels; counted base 0 as NeuroScope
        intervals:   (:,2) float = None, time intervals to load, if None, load all data
        skip:        int = 0, number of records to skip after each record is read (to subsample data)
        cat:         bool = True, concatenate loaded data along time dimension; if False, return a list of arrays for each interval
        trim:        bool = False, trim each loaded chunk of data so that they all have the same number of time points (useful if
                    'intervals' are of the same length)

    output:
        data:        (records, channels) dtype, data for each channel, each row is a record; list of arrays if 'cat' is False
        t:           (records,) float, time of each record; list of arrays if 'cat' is False (contrary to FMAT standard 't' returned
                     separately from 'data' to preserve different data types)
    """

    file_root = pathlib.Path(session).with_suffix("")
    dat_file = file_root.with_suffix(".lfp" if lfp else ".dat")

    # load parameters from .xml
    tree = xml.etree.ElementTree.parse(file_root.with_suffix(".xml"))
    root = tree.getroot()
    frequency = float(root.find(".//lfpSamplingRate" if lfp else ".//samplingRate").text)
    n_channels = int(root.find(".//nChannels").text)

    if dtype is None: dtype = np.int16
    if channels is not None: channels = np.array(channels, ndmin=1)
    if skip is None: skip = 0
    if cat is None: cat = True
    if intervals is None: intervals = [[0,np.inf]]
    intervals = np.array(intervals, ndmin=2)

    # handle empty output
    if intervals.size == 0:
        if channels is None:
            channels = np.arange(n_channels)
        results = np.empty((0,len(channels))) if cat else [np.empty((0,len(channels)))]
        t = np.empty(0) if cat else [np.empty(0)]
        return results, t

    sample_size = np.dtype(dtype).itemsize
    file_size = dat_file.stat().st_size
    results = []
    t = []
    min_len = np.inf
    with open(dat_file, 'rb') as f:
        for start, stop in intervals:

            # locate 'start' in file
            record_offset = int(np.floor(start * frequency))
            byte_offset = record_offset * n_channels * sample_size
            f.seek(byte_offset)

            # copute number of records to read
            if np.isinf(stop):
                remaining_bytes = file_size - byte_offset
                n_records = remaining_bytes // (n_channels * sample_size)
            else:
                n_records = int(np.floor((stop-start) * frequency))
            max_records = (file_size - byte_offset) // (n_channels * sample_size)
            n_records = min(n_records,max_records)

            raw = np.fromfile(f,dtype=dtype,count=n_records*n_channels).reshape((-1,n_channels))
            if raw.size == 0:
                break

            # select requested channels
            if channels is not None:
                raw = raw[:,channels]
            # apply skipping
            if skip > 0:
                raw = raw[::skip+1]

            results.append(raw)
            t.append(np.linspace(start, start+raw.shape[0]/frequency*(skip+1), raw.shape[0]))
            min_len = min(min_len,raw.shape[0])

    # handle empty output
    if len(results) == 0:
        if channels is None: channels = np.arange(n_channels)
        results = [np.empty((0,len(channels)),dtype=dtype)]
        t = [np.empty(0)]

    if trim:
        results = [r[:min_len,:] for r in results]
        t = [_t[:min_len] for _t in t]

    # concatenate results from intervals
    if cat:
        results = np.vstack(results)
        t = np.concatenate(t)

    return results, t


def loadLFP(session:str|PathLike[str], dtype=None, channels=None, intervals=None, skip:int=None, cat:bool=None,
            trim:bool=None, **kwargs):
    """load LFP data for a session, which is organized in records: chunks of data containing one sample for each channel
    wrapper around ``loadWideband``

    Args:
        session:     path to session's .xml file, .dat file must be in session folder
        dtype:       data type encoded in the .dat file, default np.int16
        channels:    (:,) int = None, channels to load, if None, load all channels; counted base 0 as NeuroScope
        intervals:   (:,2) float = None, time intervals to load, if None, load all data
        skip:        int = 0, number of records to skip after each record is read (to subsample data)
        cat:         bool = True, concatenate loaded data along time dimension; if False, return a list of arrays for each interval
        trim:        bool = False, trim each loaded chunk of data so that they all have the same number of time points (useful if
                    'intervals' are of the same length)

    output:
        data:        (records, channels) dtype, data for each channel, each row is a record; list of arrays if 'cat' is False
        t:           (records,) float, time of each record; list of arrays if 'cat' is False (contrary to FMAT standard 't' returned
                     separately from 'data' to preserve different data types)
    """

    return loadWideband(session=session, lfp=True, dtype=dtype, channels=channels, intervals=intervals, skip=skip,
                        cat=cat, trim=trim, **kwargs)


def makeAnatFile(session:str|PathLike[str]):
    """save anat file in standard FMAT format, prepending metadata header"""
    print('implement!')

    return


def printXML(session:str|PathLike[str]):
    """simple utility to print contents of a session's .xml file"""

    def print_xml(element,level=0):
        indent = "  " * level
        # print tag and attributes
        print(f"{indent}{element.tag}",end="")
        if element.attrib:
            print(f" {element.attrib}",end="")
        # print text if present
        text = element.text.strip() if element.text else ""
        if text:
            print(f" -> {text}",end="")
        print()
        # recurse into children
        for child in element:
            print_xml(child,level+1)

    tree = xml.etree.ElementTree.parse(pathlib.Path(session).with_suffix(".xml"))
    root = tree.getroot()
    print_xml(root)

    return

# functions to run batch

def readBatchFile(file_path:str|PathLike[str]):
    # read batch file
    #
    # arguments:
    #     file_path    batch file
    #
    # output:
    #     sessions     DESCRIBE
    #     args         DESCRIBE
    
    sessions = []
    args = []

    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
    except OSError:
        raise IOError(f"Unable to open {file_path}")

    for line in lines:

        # strip spaces, remove inline comments (anything after a %)
        line = line.strip().split('%',1)[0].strip()

        # split into words
        words = line.split()
        if not words:
            continue

        # first word is the session name
        sessions.append(words[0])

        # remaining words are arguments
        session_args = []
        for w in words[1:]:
            try:
                # evaluate numbers, lists, etc.
                value = ast.literal_eval(w)
            except (ValueError, SyntaxError):
                # if not a literal, keep as string
                value = w
            session_args.append(value)

        args.append(session_args)

    return sessions, args


def _batchWorker(payload):
    # private function to unpack payload and dispatch it to `func` inside runBatc
    i, func, session, args, extra_args, kwargs, seed, common_kwargs = payload
    try:
        result = func(session, *args, *extra_args, **kwargs, **seed, **common_kwargs)
        return i, result
    except Exception as e:
        return -i-1, e


def runBatch(batch_file:str|PathLike[str], func:Callable, args:list[list[Any]]=None, rnd_seed:str=None, kwargs:dict|list[dict]=None, ignore_args:bool=False,
             sessions:list[int]=None, parallel:bool|int=None, drop_fail:bool=None, verbose:bool=None, **common_kwargs) -> tuple[list, ...]:
    """run a routine on multiple sessions

    Args:
        batch_file:     path to batch file
        func:           callable to call for each session, must take session path as first argument
        args:           optional positional arguments for `func`, a list of lists (one per session) or a single list applied to all
        rnd_seed:       name of a keyword argument passed to `func`, holding a spawned numpy random seed, useful when random numbers
                        are generated in `func` and `parallel` = True, defaults to no seeding
        kwargs:         optional keyword arguments for `func`, a dict per session or one applied to all
        ignore_args:    if True, ignore extra arguments from batch file, defaults to False
        sessions:       indices of session to process, defaults to all sessions from batch file
        parallel:       if True, parallelize calls of `func` with ``loky.get_reusable_executor``, if int, it also specifies
                        the number of workers, defaults to no parallelization
        drop_fail:      if True, drop sessions that fail, defaults to False
        verbose:        if True, log progress, defaults to True
        common_kwargs:  all extra key-word arguments are passed to every call of `func`

    Returns:
        variable outputs matching `func`'s signature
    """

    if verbose is None: verbose = True
    
    # parse batch file
    sessions_list, extra_args = readBatchFile(batch_file)
    if sessions is not None:
        if not isinstance(sessions, collections.abc.Iterable):
            sessions = [sessions]
        sessions_list = [sessions_list[i] for i in sessions]
        extra_args = [extra_args[i] for i in sessions]
    n_sessions = len(sessions_list)
    if ignore_args:
        extra_args = [[]] * n_sessions
    
    # validate optional arguments
    if args is None:
        args = [[]]
    if len(args) == 1:
        args = args * n_sessions
    elif len(args) != n_sessions:
        raise ValueError("Argument 'args' must contain one list per session")
    if rnd_seed is not None:
        seed_gen = np.random.SeedSequence()
        seeds = seed_gen.spawn(n_sessions)
        seeds = [{rnd_seed: s} for s in seeds]
    else:
        seeds = [{}] * n_sessions
    if kwargs is None:
        kwargs = [{}]
    elif isinstance(kwargs,dict):
        kwargs = [kwargs]
    if len(kwargs) == 1:
        kwargs = kwargs * n_sessions
    elif len(kwargs) != n_sessions:
        raise ValueError("Argument 'kwargs' must contain one dict per session")
    
    verbose and print(f"\nStarting Batch, {datetime.datetime.now()} \n")
    results = [None] * n_sessions
    errors = {}
    RED = "\033[31m"
    RESET = "\033[0m"

    # 1. Serial Batch
    if not parallel:
        for i, session in enumerate(sessions_list):
            verbose and print(f'Batch progress: {session}, {i+1} out of {n_sessions}')
            try:
                results[i] = func(session,*args[i],*extra_args[i],**kwargs[i],**seeds[i],**common_kwargs)
            except Exception as e:
                # log error to console
                errors[-i-1] = e
                print(f'Error in session {session}\n{str(e)}\nTraceback:')
                tb = e.__traceback__
                while tb:
                    fcode = tb.tb_frame.f_code
                    print(f'{RED}{fcode.co_filename}, line {tb.tb_lineno}, in {fcode.co_name}{RESET}')
                    tb = tb.tb_next
            verbose and print()

    # 2. Parallel Batch
    else:
        # pack arguments into payloads
        payloads = [(i,func,s,args[i],extra_args[i],kwargs[i],seeds[i],common_kwargs) for i, s in enumerate(sessions_list)]
        if parallel is True:
            parallel = None # to keep default max_workers
        with loky.get_reusable_executor(max_workers=parallel) as ex:
            for i, result in ex.map(_batchWorker, payloads):
                if i >= 0:
                    results[i] = result
                else:
                    errors[i] = result
        # log errors to console
        for i, e in errors.items():
            print(f'Error in session {sessions_list[-i-1]} ({-i-1})\n{str(e)}\nTraceback:')
            tb = e.__traceback__
            while tb: # NOT WORKING FOR NOW
                fcode = tb.tb_frame.f_code
                print(f'{RED}{fcode.co_filename}, line {tb.tb_lineno}, in {fcode.co_name}{RESET}')
                tb = tb.tb_next

    # determine output number (expected to be constant across func calls)
    n_outs = None
    valid = []
    for result in results:
        valid.append(result is not None)
        if n_outs is None and result is not None:
            if isinstance(result, tuple):
                n_outs = len(result)
            else:
                n_outs = 0 # 0 marks the single output case
    # assign outputs
    if n_outs is None:
        outputs = [[None] * n_sessions]
    else:
        outputs = [[] for _ in range(max(n_outs,1))]
        for i in range(n_sessions):
            if not valid[i] and n_outs:
                results[i] = [None] * n_outs
            if valid[i] or not drop_fail:
                if n_outs == 0:
                    outputs[0].append(results[i])
                else:
                    for j in range(n_outs):
                        outputs[j].append(results[i][j])

    verbose and print(f'Batch completed with {len(errors)} errors, {datetime.datetime.now()}')
    
    return tuple(outputs) if n_outs else outputs[0]