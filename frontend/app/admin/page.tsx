"use client";

import React, { useEffect, useState } from "react";
import GovShell from "@/components/GovShell";
import { api } from "@/services/api";
import { User } from "@/types";

export default function AdminPage() {
  const [users, setUsers] = useState<User[]>([]);
  const [logs, setLogs] = useState<any[]>([]);
  const [retentionDays, setRetentionDays] = useState(90);
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("Verification Officer");
  const [msg, setMsg] = useState<string | null>(null);

  const load = async () => {
    try {
      const [uRes, lRes] = await Promise.all([api.getUsers(), api.getAuditLogs()]);
      setUsers(uRes.users);
      setLogs(lRes.logs);
      setRetentionDays(lRes.retention_days);
    } catch (e: any) {
      setMsg(e.message || "Admin access required.");
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg(null);
    await api.createUser({ email, full_name: fullName, password, role });
    setEmail("");
    setFullName("");
    setPassword("");
    setMsg("User created.");
    load();
  };

  const toggleActive = async (u: User) => {
    await api.updateUser(u.id, { is_active: !u.is_active });
    load();
  };

  const saveRetention = async () => {
    await api.updateRetention(retentionDays);
    setMsg(`Retention policy updated to ${retentionDays} days.`);
  };

  return (
    <GovShell>
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-bold text-[#0B2545]">Administration, RBAC & Audit Logs</h1>
          <p className="text-sm text-slate-600">Manage authorized officers, data-retention policy, and DPDP audit logs.</p>
        </div>

        {msg && <div className="p-3 rounded-lg bg-blue-50 border border-blue-200 text-blue-900 text-xs">{msg}</div>}

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <form onSubmit={handleCreateUser} className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-3">
            <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">Create User</h2>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="Email"
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg"
            />
            <input
              type="text"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Full Name"
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg"
            />
            <input
              type="password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Initial Password"
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg"
            />
            <select
              value={role}
              onChange={(e) => setRole(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
            >
              <option value="Verification Officer">Verification Officer</option>
              <option value="Reviewer">Reviewer</option>
              <option value="Administrator">Administrator</option>
            </select>
            <button type="submit" className="w-full py-2 rounded-lg bg-[#0B2545] text-white text-xs font-semibold">
              Create Account
            </button>
          </form>

          <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold text-[#0B2545] uppercase tracking-wider">Authorized Users</h2>
              <div className="flex items-center gap-2 text-xs">
                <span>Retention (days):</span>
                <input
                  type="number"
                  value={retentionDays}
                  onChange={(e) => setRetentionDays(Number(e.target.value))}
                  className="w-20 px-2 py-1 border border-slate-300 rounded"
                />
                <button onClick={saveRetention} className="px-3 py-1 rounded bg-[#1E40AF] text-white font-semibold">
                  Save
                </button>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2">Name</th>
                    <th className="px-3 py-2">Email</th>
                    <th className="px-3 py-2">Role</th>
                    <th className="px-3 py-2">Status</th>
                    <th className="px-3 py-2">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {users.map((u) => (
                    <tr key={u.id}>
                      <td className="px-3 py-2 font-medium">{u.full_name}</td>
                      <td className="px-3 py-2">{u.email}</td>
                      <td className="px-3 py-2">{u.role}</td>
                      <td className="px-3 py-2">{u.is_active ? "ACTIVE" : "DISABLED"}</td>
                      <td className="px-3 py-2">
                        <button
                          onClick={() => toggleActive(u)}
                          className="text-[#1E40AF] font-semibold hover:underline"
                        >
                          {u.is_active ? "Disable" : "Enable"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-200 font-bold text-sm text-[#0B2545] uppercase tracking-wider">
            Security Audit Logs (DPDP-Compliant — No Raw PII/Passwords Logged)
          </div>
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 uppercase border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2">Timestamp</th>
                  <th className="px-4 py-2">Actor</th>
                  <th className="px-4 py-2">Action</th>
                  <th className="px-4 py-2">Resource</th>
                  <th className="px-4 py-2">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {logs.map((l) => (
                  <tr key={l.id}>
                    <td className="px-4 py-2 font-mono">{l.created_at}</td>
                    <td className="px-4 py-2">{l.user_email || "System"}</td>
                    <td className="px-4 py-2 font-semibold">{l.action}</td>
                    <td className="px-4 py-2">{l.resource_type} {l.resource_id ? `(${l.resource_id})` : ""}</td>
                    <td className="px-4 py-2 text-slate-500">{l.details || "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </GovShell>
  );
}
